# Data

`sms.tsv` is the SMS Spam Collection: 5,574 labelled SMS messages (4,827 ham, 747 spam),
originally published by Almeida, Hidalgo and Silva (2011) and distributed by the UCI Machine
Learning Repository. This copy is the tab-separated version used in public tutorials:

- Source of this file: https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv
- Original paper: https://doi.org/10.1109/ICMLA.2011.31
- UCI page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Format: one message per line, `label<TAB>text`, label is `ham` or `spam`. It is bundled here so
`textguard evaluate` reproduces the numbers in the README without a download step.
