# Paper selection: Bryan Wilder (Carnegie Mellon University)

Checked 2026-12-09. Candidates are papers from 2023 on, taken from his publication page (https://bryanwilder.github.io/publications/) and checked against their arXiv abstract pages. Authorship lists come from the arXiv metadata; affiliations come from the paper PDF where it was read. Licenses were read from the LICENSE file at the repository head through raw.githubusercontent.com.

Feasibility gate (all must pass): authorship verified, open access, code released with a license, data public with a license, runs on a CPU-only Apple laptop with free tools, and the effect still shows at a scale the laptop can run.

Substance scores: scientific value 30, centrality to his work 25, headroom for a new result 20, scale invariance 15, application and fit 10.

## Chosen paper

**Utility-Directed Conformal Prediction (ICLR 2025), arXiv:2410.01767v2.** The study brief fixes this paper, and it also passes the gate and has the highest substance score of the eight below. Its released artifact is the model softmax outputs and labels, so the headline table can be recomputed exactly from released outputs on a CPU in minutes, with no image model to retrain. The backup, if the gate had failed, was Decision-Focused Evaluation of Worst-Case Distribution Shift (candidate 5).

## Candidates

### 1. Utility-Directed Conformal Prediction: A Decision-Aware Framework for Actionable Uncertainty Quantification

- Venue and year: ICLR 2025 (PDF header "Published as a conference paper at ICLR 2025"); arXiv v1 2 Oct 2024, v2 28 Feb 2025.
- Authors: Santiago Cortes-Gomez, Carlos Patiño, Yewon Byun, Zhiwei Steven Wu, Eric Horvitz, Bryan Wilder (last author). Affiliations in the PDF: Machine Learning Department, Carnegie Mellon University (Cortes-Gomez, Byun, Wu, Wilder); University of Amsterdam (Patiño); Microsoft (Horvitz). Cortes-Gomez and Byun are listed as his PhD students on his group page.
- Open access: https://arxiv.org/abs/2410.01767
- Code: https://github.com/cmpatino/utility_driven_prediction, commit f584ba664bdf9b965e91bfc363dc0dc40a602be5 (27 Feb 2025), MIT License (LICENSE read: "Copyright (c) 2025 Carlos Miguel Patiño").
- Data: https://huggingface.co/datasets/cmpatino/utility_driven_prediction, revision fe7136c53f44af43b0dc598b809fee35622b9ac0, license MIT (dataset card), 1,492,744,035 bytes in total. It holds per-dataset softmax outputs (model_predictions.npy), labels.npy, embeddings and checkpoints for CIFAR-100, Fitzpatrick, Fitzpatrick Clean, iNaturalist and ImageNet. The separable-loss table needs only the predictions and labels (about 0.2 to 21 MB per dataset) plus the CIFAR-100 embeddings (200 MB) that the dataset constructor loads. The licenses of the underlying image datasets were not checked; this study uses only the released model outputs and labels.
- Gate: authorship pass; access pass; artifact pass (MIT); data pass (MIT); compute pass (numpy and scikit-learn on CPU; the README gives under 10 minutes on 8 cores for both Fitzpatrick sets, about 1 hour for CIFAR-100, about 12 hours for ImageNet, most of it in the greedy methods); scale pass (the separable-loss results are computed on the full released test splits, so no downscaling is needed for Fitzpatrick, Fitzpatrick Clean and CIFAR-100).
- Known artifact issues: requirements.txt contains a machine-local `pip @ file:///...` line that will not install; the shipped configs set `n_trials` to 1 and `lambdas` to [0, 0.01], while the paper reports 10 runs and the grid {0.001, 0.01, 0.1, 1, 10}.
- Scores: scientific value 25, centrality 22, headroom 16, scale invariance 14, application and fit 9. Total 86 of 100.

### 2. Valid Inference with Imperfect Synthetic Data

- Venue and year: NeurIPS 2025 (arXiv comment "NeurIPS 2025"); arXiv:2508.06635.
- Authors: Yewon Byun, Shantanu Gupta, Zachary C. Lipton, Rachel Leah Childers, Bryan Wilder (last author). Affiliations not read in this stage.
- Open access: https://arxiv.org/abs/2508.06635
- Code: no repository link found on the arXiv HTML page or his publication page.
- Data: not checked.
- Gate: authorship pass; access pass; artifact fail (no code located); compute not assessed (the method uses language-model generated synthetic data).
- Scores: scientific value 24, centrality 20, headroom 14, scale invariance 8, application and fit 6. Total 72.

### 3. Predicting Language Models' Success at Zero-Shot Probabilistic Prediction

- Venue and year: Findings of EMNLP 2025 (arXiv comment); arXiv:2509.15356.
- Authors: Kevin Ren, Santiago Cortes-Gomez, Carlos Miguel Patiño, Ananya Joshi, Ruiqi Lyu, Jingjing Tang, Alistair Turcan, Khurram Yamin, Steven Wu, Bryan Wilder (last author).
- Open access: https://arxiv.org/abs/2509.15356
- Code: https://github.com/kkr36/llm-eval. No LICENSE, LICENSE.md or LICENSE.txt at the repository head (HTTP 404 for all three), so the code could only be used privately.
- Data: many tabular datasets; licenses not checked.
- Gate: authorship pass; access pass; artifact fail for public use (no license); compute partial (needs language-model queries over many datasets; the README tells users to subsample to fit).
- Scores: scientific value 20, centrality 18, headroom 14, scale invariance 7, application and fit 7. Total 66.

### 4. Auditing Fairness by Betting

- Venue and year: NeurIPS 2023 (arXiv comment "Accepted to NeurIPS 2023"); arXiv:2305.17570.
- Authors: Ben Chugg, Santiago Cortes-Gomez, Bryan Wilder, Aaditya Ramdas (third of four).
- Open access: https://arxiv.org/abs/2305.17570
- Code: https://github.com/bchugg/auditing-fairness, MIT License ("Copyright (c) 2023 Ben Chugg").
- Data: census experiments per the README; data license not checked in this stage.
- Gate: authorship pass; access pass; artifact pass; data not verified; compute likely pass (sequential tests on tabular data).
- Scores: scientific value 24, centrality 16, headroom 12, scale invariance 14, application and fit 5. Total 71.

### 5. Decision-Focused Evaluation of Worst-Case Distribution Shift

- Venue and year: UAI 2024 (arXiv comment); arXiv:2407.03557.
- Authors: Kevin Ren, Yewon Byun, Bryan Wilder (last author).
- Open access: https://arxiv.org/abs/2407.03557
- Code: https://github.com/lasilab/worst-case-eval (linked from the arXiv HTML), MIT License ("Copyright (c) 2024 lasilab").
- Data: not checked.
- Gate: authorship pass; access pass; artifact pass; data and compute not verified in this stage.
- Scores: scientific value 22, centrality 20, headroom 14, scale invariance 10, application and fit 6. Total 72. Named backup.

### 6. Comparing Targeting Strategies for Maximizing Social Welfare with Limited Resources

- Venue and year: ICLR 2025 (arXiv comment "Accepted to ICLR 2025 as a Poster"); arXiv:2411.07414.
- Authors: Vibhhu Sharma, Bryan Wilder (last author).
- Open access: https://arxiv.org/abs/2411.07414
- Code: no repository link found on the arXiv HTML page.
- Data: randomized-trial datasets; not checked.
- Gate: authorship pass; access pass; artifact fail (no code located).
- Scores: scientific value 20, centrality 22, headroom 12, scale invariance 12, application and fit 5. Total 71.

### 7. OEUVRE: OnlinE Unbiased Variance-Reduced loss Estimation

- Venue and year: AISTATS 2026 (publication page); arXiv:2510.22744.
- Authors: Kanad Pardeshi, Bryan Wilder, Aarti Singh (second of three).
- Open access: https://arxiv.org/abs/2510.22744
- Code: no repository link found on the arXiv HTML page.
- Gate: authorship pass; access pass; artifact fail (no code located).
- Scores: scientific value 18, centrality 14, headroom 12, scale invariance 14, application and fit 4. Total 62.

### 8. Beliefs and Behavior in Language Models

- Venue and year: preprint, arXiv:2609.07943 (7 Sep 2026); the publication page says "To be presented at IASEAI'27".
- Authors: Alex Smolin, Bryan Wilder (second of two).
- Open access: https://arxiv.org/abs/2609.07943
- Code: https://github.com/bwilder0/llm_beliefs_replication, MIT License ("Copyright (c) 2026 Alex Smolin and Bryan Wilder").
- Data and compute: not checked; the replication package covers language-model experiments.
- Gate: authorship pass; access pass; artifact pass; compute not verified; not yet peer reviewed.
- Scores: scientific value 20, centrality 18, headroom 12, scale invariance 6, application and fit 5. Total 61.

## Why the winner won

Candidate 1 is the only one where the released artifact is the model outputs themselves. That makes the headline table (Table 4, separable loss, sum of penalties per set) recomputable exactly on a laptop, and it leaves room for one new test: building sets with the costs the method assumes, then scoring them with costs that differ from those assumptions. The paper does not test this case. Candidates 2, 6 and 7 have no located code; candidate 3 has no license; candidates 4, 5 and 8 have MIT code but unverified data and compute, and score lower on centrality or headroom.
