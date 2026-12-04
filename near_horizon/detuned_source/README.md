# Detuned source in the throat

The fixed factored source has weight w=h+1+eta. Measure frequency in surface-gravity units and take the ingoing horizon solution with a single outer branch. From the checkout root run:

* `python -B near_horizon/detuned_source/closed_form.py` compares the gamma quotient with independent two-ended Frobenius matching, then checks four normalized pole residues by contour quadrature.
* `python -B near_horizon/detuned_source/continuation.py` differentiates the two beta overlaps. Holding the physical source fixed changes the first-overtone coefficient by 1.076−0.355i for s=−2.
* `python -B near_horizon/detuned_source/profile_fit.py` fits one complex multiple of the equivariant profile to the exported spherical source on unfilled nodes with 0.06 ≤ |u| ≤ 0.6. The relative rms uses the weights for |du| and the factored source. The source samples and independent Kerr residues are in ../../third_order_kerr/pole_background.

The proportionality constant of the gamma quotient cancels between frequencies. The continuation and profile fit test distinct assumptions.
