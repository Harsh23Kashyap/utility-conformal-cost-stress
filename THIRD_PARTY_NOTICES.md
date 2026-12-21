# Third-party notices

## Shipped inside the website build

- Epilogue (Tyler Finck, ETC), SIL Open Font License 1.1, from the npm package @fontsource-variable/epilogue 5.3.1; licence checked with `fonts.py google "Epilogue" --info` (Google Fonts METADATA licence: OFL).
- Spectral (Production Type), SIL Open Font License 1.1, from the npm package @fontsource/spectral 5.3.1; licence checked the same way (METADATA licence: OFL).
- Lucide icons (arrow-right, download, play, chevron-left, chevron-right, rotate-ccw), lucide-static 1.68.0, ISC licence, inlined as SVG paths in website/index.html and website/src/main.ts.
- tasteskill 2.5.1 (github.com/Leonxlnx/taste-skill), MIT licence, Copyright (c) 2026 Leonxlnx, copied unchanged and listed in deployment/THIRD_PARTY_FILES.txt: website/public/assets/moments/moments.js, website/public/assets/moments/lib.js, website/public/assets/moments/line-carries-colour/moment.js, website/public/assets/moments/line-carries-colour/moment.css and the moment's meta.json.

## Used to design and check the website, not shipped

- unslop by Damir Sokolovsky (@heydamir), CC BY 4.0: the nine-pass method, the signs list and the token tables used for website/UNSLOP_REVIEW.md.
- tasteskill 2.5.1 (MIT): copy rules, layout rules and the finish gate scripts used for website/TASTE_REVIEW.md.
- Vite and TypeScript (MIT and Apache-2.0) build the site; they are dev dependencies and are not shipped.

## Data and code read by the study

- Cortes-Gomez, Patino, Byun, Wu, Horvitz and Wilder, Utility-Directed Conformal Prediction (ICLR 2025, arXiv:2410.01767).
- github.com/cmpatino/utility_driven_prediction, MIT licence.
- huggingface.co/datasets/cmpatino/utility_driven_prediction, MIT licence, revision fe7136c (softmax outputs and labels).

## Python environment, installed from uv.lock, not shipped

- numpy 1.26.4, pandas 2.2.1, scipy 1.13.1, scikit-learn 1.4.1.post1 (BSD 3-Clause), tqdm 4.66.3 (MPL 2.0 and MIT), python-dotenv 1.0.1 (BSD 3-Clause), pyarrow 16.1.0 (Apache-2.0), pytest 8.3.3 (MIT). Pins follow the authors' requirements.txt.
