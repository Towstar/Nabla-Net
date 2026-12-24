# Dataset credits

The following UCI Machine Learning Repository tables are distributed under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
([legal text](https://creativecommons.org/licenses/by/4.0/legalcode.en)).
The MIT license covers NablaNet code. Use of these tables implies no endorsement
by their creators, institutions or UCI. The archive, selected member and
packaged-file checksums are recorded in [the manifest](data/manifest.json).

## Combined Cycle Power Plant

Pınar Tüfekci and Heysem Kaya. Tüfekci, P., & Kaya, H. (2014).
*[Combined Cycle Power Plant](https://doi.org/10.24432/C5002N)* [Dataset].
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

NablaNet converts the first complete worksheet of the XLSX workbook to CSV.
All observations, their order and numeric strings are preserved. The other
shuffled copies and the redundant spreadsheet format are omitted.

The archive's Readme requests these additional citations.

- Pınar Tüfekci (2014). [Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods](https://doi.org/10.1016/j.ijepes.2014.02.027). *International Journal of Electrical Power & Energy Systems*, 60, 126–140.
- Heysem Kaya, Pınar Tüfekci and Sadık Fikret Gürgen (2012). Local and Global Learning Methods for Predicting Power of a Combined Gas & Steam Turbine. *ICETCEE*, Dubai, 13–18.

## Letter Recognition

David Slate (David J. Slate, Odesta Corporation). Slate, D. (1991).
*[Letter Recognition](https://doi.org/10.24432/C5ZP40)* [Dataset].
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/59/letter+recognition).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

NablaNet embeds the original numerical table byte for byte, including row
order. The loader maps A–Z to integer class IDs 0–25 and retains the original
labels as class names. The source metadata references P. W. Frey and D. J.
Slate (1991), “Letter Recognition Using Holland-style Adaptive Classifiers,”
*Machine Learning* 6(2).

## Synthetic benchmarks

NablaNet independently generates the equation benchmarks from mathematical
models. They contain no third-party training tables.
