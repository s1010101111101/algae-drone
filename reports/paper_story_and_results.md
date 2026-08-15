# Recommended paper story and key results

## Central argument

The paper should not claim that an imaging drone directly detects cyanotoxins. The evidence supports a more defensible and interesting argument: satellite and drone images can screen for bloom-related pigments, but toxicity still requires laboratory measurement. The Crazyflie AI Deck is valuable because it can examine shoreline or localized features at a much finer scale than a whole-waterbody satellite summary.

## Results sequence

1. **Monitoring coverage is broad but uneven.** The FHABS event table contains 2,220 events, while the WQP queries contain thousands of laboratory and field results. Only 160 of 323 unique WQP stations fall strictly inside an SFEI satellite polygon.
2. **Satellite products correspond to bloom pigments.** After aligning field samples with the rolling 7-day satellite maximum ending on the same date, Spearman correlations were 0.53 for chlorophyll-a (n=293) and 0.65 for phycocyanin (n=178).
3. **The toxin relationship is weaker.** The microcystin correlation was 0.22 (n=114). This supports treating image-derived products as bloom screens rather than toxin measurements.
4. **A signal is present before some high field dates.** At Clear Lake, the seasonally normalized satellite AUC seven days before field sampling was 0.82 for high phycocyanin, 0.66 for high microcystin, and 0.57 for high chlorophyll-a. This is a lead-time association, not proof of initial bloom detection.
5. **Clear Lake is the strongest benchmark site.** The available field--satellite comparisons are concentrated there, and 26 named FHABS events fall inside its satellite polygon. A proof-of-concept flight at another lake would need new same-day field sampling.

## Suggested paper claim

> A low-cost autonomous drone could complement satellites by providing fine-scale bloom imagery at locations and times where statewide validation is sparse. Its performance should be evaluated against field pigments for bloom screening, while laboratory toxin measurements remain necessary for public-health decisions.

## Claims to avoid

- Do not call an FHABS advisory laboratory confirmation.
- Do not interpret case status as bloom severity.
- Do not claim that the lead-time analysis identifies the first day of a bloom.
- Do not claim statewide satellite accuracy because most exact-date comparisons come from Clear Lake.
- Do not claim drone accuracy until flight images are scored against matched satellite pixels and field samples.
