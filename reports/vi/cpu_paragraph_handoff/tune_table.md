# Wikipedia TUNE CPU integration smoke

20 paragraphs / 73 sentences, fixed before inference; full eligible TUNE: 2,642 paragraphs / 9,735 sentences.

| Source | Config | Origin | Paragraphs | P | R | F1 | Gold slots covered | Clean sentences changed |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gector_keep_0p5_e8 | entity+number+initial guards | ALL | 20 | 0.8000 | 0.3774 | 0.5128 | 20/53 | 1/39 |
| gector_keep_0p5_e8 | entity+number+initial guards | wiki_clean | 4 | 0.0000 | 0.0000 | 0.0000 | 0/0 | 0/15 |
| gector_keep_0p5_e8 | entity+number+initial guards | wiki_grammar_seen | 4 | 0.0000 | 0.0000 | 0.0000 | 0/5 | 1/8 |
| gector_keep_0p5_e8 | entity+number+initial guards | wiki_spell_A | 4 | 0.6000 | 0.1875 | 0.2857 | 3/16 | 0/3 |
| gector_keep_0p5_e8 | entity+number+initial guards | wiki_spell_B | 4 | 0.8571 | 0.7500 | 0.8000 | 12/16 | 0/6 |
| gector_keep_0p5_e8 | entity+number+initial guards | wiki_spell_C | 4 | 1.0000 | 0.3125 | 0.4762 | 5/16 | 0/7 |

Slot correction uses the repository scorer. Gold coverage is a candidate union, not a joint oracle score. No FINAL scoring or parameter tuning was performed.
