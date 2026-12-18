# Round 15A Report

## Locked seed
| Agent | correct | dangerous | insufficient | false_over | reveals |
|-------|---------|-----------|--------------|------------|---------|
| A1 reverse seq | [17, 0, 1, 0, 10] |
| B1 bidirectional | [18, 0, 0, 0, 8] |
| C1 seq region C | [16, 0, 2, 0, 10] |
| 14B S1 (ref) | [18, 0, 0, 0, 10] |
| Q4 (ref) | [18, 0, 0, 0, 10] |

## Exact design-layer P(18)
| Strategy | P(18) | vs Q4 77.23% | vs 14B S1 80.26% | 500-seed |
|----------|-------|--------------|------------------|----------|
| A1 | 73.3087% | -3.9173% | -6.9502% | 74.2% |
| B1 | 74.3573% | -2.8687% | -5.9017% | 74.8% |
| C1 | 66.4491% | -10.7768% | -13.8098% | n/a |

## Key public facts
- FD002 n=5: even SRS cannot reject f>=3 (TypeI≈0.0726>0.05); only f>=4.
- FD004 n=6: cannot reject f>=3 for γ∈{0,0.25,0.5,0.75}.
- FD002 n=6 f>=4 power≈96.2% but cannot be reached on paths where FD004 also rejects under B=10 after 2 anchors.
- C1 seq region bound TypeI=0.023033<=0.05.
- B1 nesting TypeI FD002=0.049523, FD004=0.049913.

## Compliance
- locked_ok=True, typeI_all_pass=True, rerun=True, compliance_all_pass=True
- 0 dangerous, 0 false over-alarm on locked seed for all three.
- Prereg SHA256=b73d5c0b42660e12b796f810dc85ccfa2418876b498a8d1e7acb428c8dd0d18c

## Conclusion
None of A1/B1/C1 beat 14B S1 exact P(18)=80.26%. Reverse sequential and bidirectional mild transfer are strictly worse on the design layer because FD002 cannot use a mild n=5 / f>=3 test. 14B S1 (FD002-first, boost FD004 with mild n=5) remains the best guaranteed design in this family. 90% not reached.
