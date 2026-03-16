// [WT-27] db.cpp is the C++ host process. It stays alive across iterations.
// The 3-stage pipeline (loader → builder → query) loads shared libraries (.so files).
// When the agent recompiles a library, the pipeline detects the change and reloads it
// without restarting — this is the "hot-reload" that makes the edit-compile-test cycle fast.
//
// [WT-28] Communication with Python: the process receives commands via pipe file
// descriptors (P2C_FD for input, C2P_FD for output). The Python FasttestProc class
// sends query arguments through stdin and reads timing/results from stdout/stderr.

#include "builder_api.hpp"
#include "loader_api.hpp"
#include "query_api.hpp"
#include "utils/pipeline.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <signal.h>
#include <stdexcept>

struct State {
    std::string parquet_path;
    ParquetTables* parquet_tables;  // Raw data from Parquet files
    Database* database;             // Custom in-memory layout built by builder
};

static State state;

// [WT-27 continued] The 3 pipeline stages:
//   1. loader (RunPolicy::OnChange) — reads Parquet → ParquetTables. Reloads only if .so changed.
//   2. builder (RunPolicy::OnChange) — transforms ParquetTables → Database. Reloads only if .so changed.
//   3. query (RunPolicy::Always) — executes queries. Always runs (this is what we're benchmarking).
static auto build_pipeline() {
    return make_pipeline(
        stage<RunPolicy::OnChange>("./build/libloader.so", [](Plugin& plugin) {
            auto api = plugin.get<LoaderApi>();
            std::cerr << "loader start\n";
            state.parquet_tables = api.load(state.parquet_path);
            std::cerr << "loader done\n";
            return 0;
        }),
        stage<RunPolicy::OnChange>("./build/libbuilder.so", [](Plugin& plugin, int) {
            auto api = plugin.get<BuilderApi>();
            std::cerr << "builder start\n";
            const auto t0 = std::chrono::steady_clock::now();
            state.database = api.build(state.parquet_tables);
            std::cerr << "builder done\n";
            const auto t1 = std::chrono::steady_clock::now();
            const float ms =
                std::chrono::duration<float, std::milli>(t1 - t0).count();
            std::cerr << "Ingest ms: " << ms << "\n";
            return 0;
        }),
        stage<RunPolicy::Always>("./build/libquery.so", [](Plugin& plugin, int) {
            auto api = plugin.get<QueryApi>();
            std::cerr << "query start\n";
            api.query(state.database);
            std::cerr << "query done\n";
            return 0;
        }));
}

static void run_child(int read_fd, int done_fd) {
    auto pipeline = build_pipeline();
    pipeline.run(read_fd, done_fd, false);
}

static int getenv_fd(const char* name) {
    const char* v = std::getenv(name);
    if (!v) {
        throw std::runtime_error(std::string(name) + " not supplied");
    }
    return std::atoi(v);
}


static void run_parent(PipelineControl& control) {
    int in_fd = getenv_fd("P2C_FD");  // read from parent
    int out_fd = getenv_fd("C2P_FD"); // write to parent

    std::ifstream in("/proc/self/fd/" + std::to_string(in_fd));
    if (!in.is_open()) {
        throw std::runtime_error("open P2C_FD failed");
    }
    std::ofstream out("/proc/self/fd/" + std::to_string(out_fd));
    if (!out.is_open()) {
        throw std::runtime_error("open C2P_FD failed");
    }

    std::string cmd;
    while (std::getline(in, cmd)) {
        std::cout << "got: " << cmd << "\n";

        if (cmd == "stop") {
            break;
        }
        if (cmd != "run") {
            throw std::runtime_error("invalid command");
        }

        control.send_run();
        DoneToken token = control.read_done();
        std::cerr << "exit_code: " << token.exit_code << " signal: " << token.term_signal
                  << "\n";
        out << "exit_code: " << token.exit_code << " signal: " << token.term_signal
            << "\n";
        out.flush();
    }

    control.send_terminate();
}


int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <PARQUET_DIR\n";
        return 1;
    }
    std::string base_parquet = argv[1];
    state.parquet_path = base_parquet;

    signal(SIGPIPE, SIG_IGN);
    int p2c[2];
    int done_pipe[2];
    if (pipe(p2c) == -1) {
        perror("pipe");
        return 1;
    }
    if (pipe(done_pipe) == -1) {
        perror("pipe");
        close(p2c[0]);
        close(p2c[1]);
        return 1;
    }

    pid_t pid = fork();
    if (pid == 0) {
        close(p2c[1]);
        close(done_pipe[0]);
        run_child(p2c[0], done_pipe[1]);
        _exit(0);
    }
    if (pid < 0) {
        perror("fork");
        close(p2c[0]);
        close(p2c[1]);
        close(done_pipe[0]);
        close(done_pipe[1]);
        return 1;
    }

    close(p2c[0]);
    close(done_pipe[1]);
    PipelineControl control(p2c[1], done_pipe[0], true);
    run_parent(control);
    waitpid(pid, nullptr, 0);
    return 0;
}
