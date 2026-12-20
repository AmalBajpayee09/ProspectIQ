# Historical dataset and model evidence

ProspectIQ uses the Bank Marketing dataset from the UCI Machine Learning Repository, specifically bank-additional-full.csv (41,188 rows). The target records historical term deposit subscription. Data reflects Portuguese campaigns from 2008 to 2010; current campaign behavior may differ.

The local bootstrap drops duration (known only after a call), fits the preprocessor on training data, tunes the decision threshold on validation and reports held-out random-split metrics. The model metadata records the exact dataset checksum and measured metrics. These results are not externally validated, and score distributions can shift over time.

Dataset citation: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0).
