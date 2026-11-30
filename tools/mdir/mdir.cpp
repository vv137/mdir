// mdir: the command line of MDIR. See docs/driver.md, Section 2.9.

#include "Commands.h"
#include "Manifest.h"

#include "mdir/Compiler/CompileCache.h"
#include "mdir/Driver/Control.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

using namespace mdir;
using namespace mdir::tool;

static llvm::cl::SubCommand runCommand("run",
                                       "Compile a run and execute it");
static llvm::cl::SubCommand emitCommand(
    "emit", "Print the program of a run instead of executing it");
static llvm::cl::SubCommand checkCommand(
    "check", "Check the input and summarize the run, outputs, and warnings");
static llvm::cl::SubCommand pinCommand("pin", "Print the resolved step graph, TOWERS shape, and barostat work as TOML");
static llvm::cl::opt<std::string> pinManifest(llvm::cl::Positional, llvm::cl::desc("<manifest>"),
                                              llvm::cl::Required, llvm::cl::sub(pinCommand));
static llvm::cl::SubCommand templateCommand(
    "template", "Print a reference control file or a standard pipeline stage");
static llvm::cl::SubCommand checkpointCommand(
    "checkpoint", "Describe a checkpoint, or compare the states of two");
static llvm::cl::SubCommand bugReportCommand(
    "bug-report", "Collect what a report of a defect in a run needs");
static llvm::cl::SubCommand versionCommand(
    "version", "Print the version and what this build supports");
static llvm::cl::SubCommand doctorCommand(
    "doctor", "Check the installation by compiling and running a small system");

static llvm::cl::opt<std::string> doctorTarget(
    "target", llvm::cl::desc("Targets to check: all (default), cpu, or gpu"),
    llvm::cl::init("all"), llvm::cl::sub(doctorCommand));
static llvm::cl::opt<unsigned> doctorTimeout(
    "timeout",
    llvm::cl::desc("Seconds that each check run may take (default 120)"),
    llvm::cl::init(120), llvm::cl::sub(doctorCommand));

static llvm::cl::opt<std::string>
    controlFile(llvm::cl::Positional, llvm::cl::desc("<control file>"),
                llvm::cl::Required, llvm::cl::sub(runCommand),
                llvm::cl::sub(emitCommand), llvm::cl::sub(checkCommand),
                llvm::cl::sub(bugReportCommand));

static llvm::cl::opt<bool> continueRun(
    "continue",
    llvm::cl::desc("Continue the run from the checkpoint of its [output] "
                   "until it has taken its 'steps', or begin it if there is "
                   "none; a complete run exits with 0"),
    llvm::cl::sub(runCommand));

static llvm::cl::opt<bool> forceContinue(
    "force",
    llvm::cl::desc("With --continue, continue past the differences of the "
                   "checkpoint's fingerprint that --continue refuses, which "
                   "the log, the manifest, and the checkpoints record"),
    llvm::cl::sub(runCommand));

static llvm::cl::opt<bool> checkJSON(
    "json", llvm::cl::desc("Print the preflight report as JSON"),
    llvm::cl::sub(checkCommand));

static llvm::cl::opt<bool> noAppend(
    "no-append",
    llvm::cl::desc("With --continue, write the outputs that follow to files "
                   "of a part of their own, <name>.partNNNN<extension>"),
    llvm::cl::sub(runCommand));

static llvm::cl::opt<std::string> maxWalltime(
    "max-walltime",
    llvm::cl::desc("Stop at the last checkpoint that leaves time for the "
                   "next interval within this wall time, given in hours or "
                   "as H:MM[:SS]; a run that stops exits with 75"),
    llvm::cl::value_desc("time"), llvm::cl::sub(runCommand));

static llvm::cl::opt<std::string>
    reportDirectory("o", llvm::cl::desc("The directory of the report"),
                    llvm::cl::value_desc("directory"),
                    llvm::cl::init("mdir-report"),
                    llvm::cl::sub(bugReportCommand));

static llvm::cl::opt<bool>
    reportRuns("run",
               llvm::cl::desc("Run as well, waiting for each kernel, and "
                              "keep the log"),
               llvm::cl::sub(bugReportCommand));

static llvm::cl::opt<Emit> stage(
    "stage", llvm::cl::desc("Which form of the program to print"),
    llvm::cl::values(
        clEnumValN(Emit::Module, "module", "As it is built (default)"),
        clEnumValN(Emit::Lowered, "lowered",
                   "As it is executed, in the LLVM dialect"),
        clEnumValN(Emit::Pipeline, "pipeline",
                   "The passes that lower it")),
    llvm::cl::init(Emit::Module), llvm::cl::sub(emitCommand));

static llvm::cl::opt<bool> emitSegments(
    "segments",
    llvm::cl::desc("Print the program of segments that a Python simulation "
                   "of the same model runs, instead of that of the run"),
    llvm::cl::sub(emitCommand));

static llvm::cl::opt<std::string> emitProfileMap(
    "profile-map",
    llvm::cl::desc("Also write the profile map of the lowered program, "
                   "which names the source of each parallel region, as "
                   "JSON to this file"),
    llvm::cl::value_desc("file"), llvm::cl::sub(emitCommand));

static llvm::cl::opt<std::string>
    templateName(llvm::cl::Positional,
                 llvm::cl::desc("<kind>: md, amber, minimize, nvt, npt, production"),
                 llvm::cl::Required, llvm::cl::sub(templateCommand));

static llvm::cl::list<std::string> checkpointFiles(
    llvm::cl::Positional, llvm::cl::desc("<checkpoint> [<checkpoint>]"),
    llvm::cl::OneOrMore, llvm::cl::sub(checkpointCommand));
static llvm::cl::opt<std::string> checkpointField(
    "print",
    llvm::cl::desc("Print a field of each particle in the order of the "
                   "input: its mass and its positions (nm), velocities "
                   "(nm/ps), or forces (kJ/mol/nm)"),
    llvm::cl::value_desc("positions|velocities|forces"),
    llvm::cl::sub(checkpointCommand));

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  llvm::cl::ParseCommandLineOptions(
      argc, argv,
      "MDIR: compiles and runs molecular dynamics\n\n"
      "  mdir run <control file> [--continue [--no-append] [--force]] "
      "[--max-walltime=<time>]\n"
      "  mdir emit <control file> [--stage=module|lowered|pipeline] "
      "[--segments] [--profile-map=<file>]\n"
      "  mdir check <control file> [--json]\n"
      "  mdir template md|amber|minimize|nvt|npt|production\n"
      "  mdir checkpoint <checkpoint> [<checkpoint>] "
      "[--print=positions|velocities|forces|fingerprint]\n"
      "  mdir bug-report <control file> [-o <directory>] [--run]\n"
      "  mdir version\n"
      "  mdir doctor [--target=all|cpu|gpu] [--timeout=<seconds>]\n");
  // The LLVM options given, with their values, are part of every key of
  // the compile cache (D397).
  mdir::compiler::recordCommandLineOptions(argc, argv);

  if (runCommand) {
    RunOptions options;
    options.continues = continueRun;
    options.appends = !noAppend;
    options.forced = forceContinue;
    if (noAppend && !continueRun) {
      llvm::errs() << "mdir: --no-append goes with --continue\n";
      return 1;
    }
    if (forceContinue && !continueRun) {
      llvm::errs() << "mdir: --force goes with --continue\n";
      return 1;
    }
    if (!maxWalltime.empty()) {
      options.maxWalltime = parseWalltime(maxWalltime);
      if (options.maxWalltime <= 0.0) {
        llvm::errs() << "mdir: expected a wall time in hours or as "
                        "H:MM[:SS], got '"
                     << maxWalltime << "'\n";
        return 1;
      }
    }
    return runControl(controlFile, Emit::Run, argv[0], options);
  }
  if (emitCommand) {
    RunOptions options;
    options.segments = emitSegments;
    options.profileMap = emitProfileMap;
    return runControl(controlFile, stage, argv[0], options);
  }
  if (checkCommand)
    return checkControl(controlFile, checkJSON);
  if (templateCommand) {
    if (templateName == "md") {
      llvm::outs() << driver::getControlTemplate();
      return 0;
    }
    if (templateName == "amber") {
      llvm::outs() << driver::getAmberControlTemplate();
      return 0;
    }
    std::string pipeline = driver::getPipelineControlTemplate(templateName);
    if (!pipeline.empty()) {
      llvm::outs() << pipeline;
      return 0;
    }
    llvm::errs() << "mdir: expected a template: md, amber, minimize, nvt, "
                    "npt, production; got '"
                 << templateName << "'\n";
    return 1;
  }
  if (pinCommand) {
    auto pins = getExecutionPins(pinManifest);
    if (!pins) {
      llvm::errs() << "mdir pin: " << llvm::toString(pins.takeError()) << "\n";
      return 1;
    }
    llvm::outs() << *pins;
    return 0;
  }
  if (checkpointCommand)
    return describeCheckpoints(checkpointFiles, checkpointField);
  if (bugReportCommand)
    return writeBugReport(controlFile, reportDirectory, reportRuns, argv[0]);
  if (versionCommand) {
    printVersion(llvm::outs());
    return 0;
  }
  if (doctorCommand)
    return doctor(doctorTarget, doctorTimeout, argv[0]);

  llvm::errs() << "mdir: expected a subcommand; see 'mdir --help'\n";
  return 1;
}
