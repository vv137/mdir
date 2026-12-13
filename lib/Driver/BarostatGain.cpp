//===- BarostatGain.cpp - The gain of C-rescale on the bonds --------------===//
//
// `[barostat] work = "AUTO"` (D469, #1084): the gain of
// one scaling on the pressure of the bonds that are not constrained, the
// choice of the closing steps that it decides, the warnings above the
// limits, and the record of the choice (#952). The derivation is in
// docs/dynamics.md, Section 2.4, and the white paper, Section 6.4.
//
//===----------------------------------------------------------------------===//

#include "mdir/Driver/System.h"
#include "mdir/Support/PhysicalConstants.h"

#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <cmath>

using namespace mdir::driver;

namespace {
/// A channel of the barostat: the axes that one strain scales together
/// and f = beta N_P dt / tau_P of its compressibility, in 1/bar.
struct Channel {
  std::vector<int> axes;
  double f = 0.0;
};

/// The coupled channels of `control`; a channel of compressibility 0 keeps
/// its axes and is left out.
std::vector<Channel> getChannels(const Control &control, double rate) {
  // The control file gives the compressibilities in 1/atm, the strains of
  // the runtime take them in 1/bar (BuilderSchedule).
  double bar = mdir::physical::barPerAtmosphere;
  std::vector<Channel> channels;
  auto add = [&](std::vector<int> axes, double compressibility) {
    if (compressibility > 0.0)
      channels.push_back({std::move(axes), compressibility / bar * rate});
  };
  if (control.anisotropic)
    for (int a = 0; a != 3; ++a)
      add({a}, control.compressibilities[a]);
  else if (control.semiIsotropic) {
    add({0, 1}, control.compressibility);
    add({2}, control.compressibilityZ);
  } else {
    add({0, 1, 2}, control.compressibility);
  }
  return channels;
}
} // namespace

void mdir::driver::resolveBarostatWork(Control &control,
                                       const System &system) {
  BarostatWorkChoice &choice = control.barostatWorkChoice;
  choice = BarostatWorkChoice();
  if (!control.barostat)
    return;
  choice.resolved = true;
  choice.trotterLimit = trotterGainLimit;
  choice.exactLimit = exactGainLimit;
  // The sum of k r0^2 over the harmonic distances that are not
  // constrained: a reader drops the bonds that SETTLE and SHAKE keep
  // (System.cpp), so those left are the flexible ones. Angles do not enter:
  // an isotropic strain keeps them, and to first order an anisotropic one
  // moves them less than it moves the bonds.
  if (const Topology *topology = system.topology.get()) {
    for (const Topology::Bond &bond : topology->bonds)
      if (bond.k > 0.0) {
        choice.stiffness += bond.k * bond.r0 * bond.r0;
        ++choice.bonds;
      }
    for (const Topology::UreyBradley &term : topology->ureyBradleys)
      if (term.force > 0.0) {
        choice.stiffness += term.force * term.r0 * term.r0;
        ++choice.bonds;
      }
  }
  choice.volume = system.box[0] * system.box[1] * system.box[2];
  choice.rate = control.barostatPeriod > 0 && control.tauP > 0.0
                    ? static_cast<double>(control.barostatPeriod) *
                          control.timestep / control.tauP
                    : 0.0;
  // The pressure of axis a moves under the strains e_b of the axes by
  //   dP_aa = -(c / V) sum_i k_i r0_i^2 <n_a^2 n_b^2> e_b,
  // <n_a^2 n_b^2> = (1 + 2 delta_ab) / 15 over the orientations of the
  // bonds, and a channel strains each of its axes by (f / 3)(P - P0), P
  // the mean of the pressures of its axes. The gain matrix of the
  // channels:
  //   M_cd = (f_d / 3) / |S_c| sum_{a in S_c} sum_{b in S_d} A_ab,
  //   A_ab = c K (1 + 2 delta_ab) / (15 V),
  // whose largest eigenvalue, for isotropic coupling
  // G = beta c K N_P dt / (9 V tau_P), multiplies a deviation of the bond
  // part of the pressure at each scaling by 1 - G.
  std::vector<Channel> channels = getChannels(control, choice.rate);
  size_t n = channels.size();
  if (n != 0 && choice.volume > 0.0 && choice.stiffness > 0.0) {
    double scale =
        mdir::physical::pressureBar * choice.stiffness / (15.0 * choice.volume);
    std::vector<double> matrix(n * n, 0.0);
    for (size_t c = 0; c != n; ++c)
      for (size_t d = 0; d != n; ++d) {
        double sum = 0.0;
        for (int a : channels[c].axes)
          for (int b : channels[d].axes)
            sum += a == b ? 3.0 : 1.0;
        matrix[c * n + d] = channels[d].f / 3.0 /
                            static_cast<double>(channels[c].axes.size()) *
                            scale * sum;
      }
    for (size_t c = 0; c != n; ++c)
      choice.channelGains.push_back(matrix[c * n + c]);
    // Every entry is positive: the largest eigenvalue is real and simple
    // (Perron and Frobenius), and the power iteration converges to it.
    std::vector<double> x(n, 1.0), y(n);
    double gain = 0.0;
    for (int iteration = 0; iteration != 200; ++iteration) {
      for (size_t c = 0; c != n; ++c) {
        y[c] = 0.0;
        for (size_t d = 0; d != n; ++d)
          y[c] += matrix[c * n + d] * x[d];
      }
      gain = *std::max_element(y.begin(), y.end());
      if (!(gain > 0.0))
        break;
      for (size_t c = 0; c != n; ++c)
        x[c] = y[c] / gain;
    }
    choice.gain = gain;
  } else {
    choice.channelGains.assign(n, 0.0);
  }

  std::string estimate = llvm::formatv(
      "G = {0:F3} from {1} bonds that are not constrained (sum of k r0^2 "
      "{2:E3} kJ/mol, V {3:F1} nm^3, N_P dt / tau_P {4:E3})",
      choice.gain, choice.bonds, choice.stiffness, choice.volume,
      choice.rate);
  // Where the intervals of coupling differ, the Trotter closing steps need
  // the barostat at every closing of the schedule
  // (D[independent-coupling-intervals]).
  int64_t period = control.getCouplingPeriod();
  bool trotterScheduled = !control.couplingIntervalsDiffer() ||
                          (control.barostatPeriod == period && period > 1);
  if (control.barostatWork == BarostatWork::Auto) {
    if (!trotterScheduled) {
      control.barostatWork = BarostatWork::Exact;
      choice.reason = llvm::formatv(
          "{0}; the interval of the barostat, {1} steps, is not the period "
          "of the closing steps, {2}, which the Trotter closing steps need "
          "where the intervals of coupling differ",
          estimate, control.barostatPeriod, period);
    } else if (choice.gain > trotterGainLimit) {
      control.barostatWork = BarostatWork::Exact;
      choice.reason = llvm::formatv("{0}, above the limit {1} of the Trotter "
                                    "closing steps",
                                    estimate, trotterGainLimit);
    } else {
      control.barostatWork = BarostatWork::Trotter;
      choice.reason = llvm::formatv("{0}, at most the limit {1} of the "
                                    "Trotter closing steps",
                                    estimate, trotterGainLimit);
    }
  } else {
    choice.reason = "as requested; " + estimate;
  }

  // Diagnoses, never refusals: the run goes on as asked.
  std::string fixes =
      "constrain the bonds ('hydrogen_bonds' or 'rigid_water' of "
      "[constraints]), lengthen 'time_constant' of [barostat], shorten "
      "'time_step' or 'interval'";
  bool trotter = control.barostatWork == BarostatWork::Trotter ||
                 control.barostatWork == BarostatWork::TrotterFirstOrder;
  if (trotter && choice.gain > trotterGainLimit)
    choice.warnings.push_back(
        {"barostat_gain_trotter",
         llvm::formatv(
             "the gain of one scaling of the barostat on the pressure of the "
             "bonds is {0}, above the limit {1} of 'work = \"{2}\"', whose "
             "closing steps scale half a step after the pressure is "
             "measured: the run may sample too warm and at too large a "
             "volume (flexible water at G = 1.22: +2.2 K and +0.7%). To "
             "lower G, {3}; or give 'work = \"EXACT\"' (or \"AUTO\", the "
             "default, which takes it above the limit)",
             estimate, trotterGainLimit,
             getBarostatWorkName(control.barostatWork), fixes)
             .str()});
  if (choice.gain > exactGainLimit)
    choice.warnings.push_back(
        {"barostat_gain",
         llvm::formatv(
             "the gain of one scaling of the barostat on the pressure of the "
             "bonds is {0}, above the limit {1} of the exact closing steps "
             "as well (flexible water at G = 1.22: +0.5 K with "
             "'work = \"EXACT\"'). To lower G, {2}",
             estimate, exactGainLimit, fixes)
             .str()});
}

llvm::json::Object mdir::driver::Control::barostatWorkRecord() const {
  const BarostatWorkChoice &choice = barostatWorkChoice;
  llvm::json::Array channels;
  for (double gain : choice.channelGains)
    channels.push_back(gain);
  // A rule of the request, the bonds, the cell, and the barostat (#952).
  return llvm::json::Object{
      {"requested", getBarostatWorkName(barostatWorkRequested)},
      {"value", getBarostatWorkName(barostatWork)},
      {"category", "rule"},
      {"reason", choice.reason},
      {"gain", choice.gain},
      {"inputs",
       llvm::json::Object{
           {"coupling", semiIsotropic ? "SEMI_ISOTROPIC"
                        : anisotropic ? "ANISOTROPIC"
                                      : "ISOTROPIC"},
           {"bonds", static_cast<int64_t>(choice.bonds)},
           {"stiffness_kj_mol", choice.stiffness},
           {"volume_nm3", choice.volume},
           {"rate", choice.rate},
           {"channel_gains", std::move(channels)},
           {"trotter_limit", choice.trotterLimit},
           {"exact_limit", choice.exactLimit}}}};
}
