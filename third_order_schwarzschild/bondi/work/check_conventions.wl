(* Frequencies are in final-mass units. Time and the positive damping rate
   are real; frequency and parameter derivatives may be complex. *)
Module[{wr, gamma, time, freq, neutral, drive, omega1, det, e, d, q, c,
        carrier, stationary, doublet, charge, expChecks, w0n, w1n, delta,
        mass, spin, dd, drift, zr, zky, km, numbers},
  freq = wr - I gamma;
  neutral = freq - Conjugate[freq];
  drive = freq + neutral;
  carrier = Exp[-I freq time + I e d Exp[-2 gamma time]/(2 gamma)];
  stationary = Exp[-I (freq+e d) time];
  doublet = Exp[-I (omega1+det) time] - Exp[-I omega1 time];
  charge = c + q Exp[-2 gamma time];
  expChecks = FullSimplify[{
     neutral + 2 I gamma, drive - wr + 3 I gamma,
     D[charge,time] + 2 gamma q Exp[-2 gamma time],
     (D[stationary, e] /. e->0) + I d time Exp[-I freq time],
     (D[carrier, e] /. e->0) - I d Exp[-I drive time]/(2 gamma),
     (D[doublet,det] /. det->0) + I time Exp[-I omega1 time]
     }, Assumptions -> Element[{wr,gamma,time},Reals] && gamma>0];
  (* Exact decimals for the input values, subsequently rounded for display. *)
  w0n = (37367168441804184 - 8896231568893570 I)/10^17;
  w1n = (34671099687916346 - 27391487529123480 I)/10^17;
  zr = 13497244861969226/10^17 + I 17257584091211524/10^18;
  zky = (73204018465387 + 12452814714762 I)/10^15;
  delta = 2 w0n-Conjugate[w0n]-w1n;
  mass = Abs[w0n]^2/(16 Pi (-Im[w0n]));
  spin = Re[w0n]/(8 Pi (-Im[w0n]));
  dd = -w0n mass+2(628830795083 + 9979348536 I)/10^13 spin;
  drift=I dd/(2 (-Im[w0n]));
  km=-I delta {zr,zky};
  numbers=N[{delta, mass,spin,drift,zr-drift,km},12];
  {expChecks,numbers}
]
