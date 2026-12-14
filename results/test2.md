Models: A 3, B 3 (YOLO11n, three seeds each); C 15 (frame network), D 15 (ConvGRU network), five training splits x three seeds each. Each cell: models with an alarm on the video.
A and B: detections of class `smoke`; in brackets `smoke` or `fire`. A dash: video too short for C and D.

| Video | Truth | Seen in the picture | Scene | A | B | C | D |
|---|---|---|---|---|---|---|---|
| kmu_001 | event | steam | indoor | 0/3 (0) | 0/3 (0) | 0/15 | 0/15 |
| kmu_013 | event | smoke | outdoor_far | 3/3 (3) | 3/3 (3) | 3/15 | 8/15 |
| kmu_015 | event | smoke, other | outdoor_far | 3/3 (3) | 3/3 (3) | 11/15 | 12/15 |
| kmu_016 | event | smoke, cloud | outdoor_far | 1/3 (1) | 1/3 (1) | 0/15 | 0/15 |
| mfire_001 | event | smoke, flame | outdoor_near | 3/3 (3) | 3/3 (3) | 0/15 | 0/15 |
| mfire_005 | event | smoke, flame | indoor | 0/3 (0) | 0/3 (0) | 5/15 | 5/15 |
| mfire_006 | event | flame, other | outdoor_near | 0/3 (3) | 0/3 (2) | 1/15 | 1/15 |
| mfire_007 | event | smoke, light | outdoor_near | 0/3 (0) | 0/3 (0) | 0/15 | 1/15 |
| mfire_008 | event | smoke, other | outdoor_near | 3/3 (3) | 2/3 (2) | 4/15 | 8/15 |
| mfire_011 | event | smoke, flame | outdoor_near | 0/3 (0) | 1/3 (1) | 13/15 | 13/15 |
| mfire_012 | event | cloud | outdoor_far | 1/3 (1) | 0/3 (0) | – | – |
| mfire_017 | event | smoke, light | indoor | 0/3 (0) | 0/3 (0) | 11/15 | 7/15 |
| mfire_019 | event | smoke, fog | outdoor_far | 1/3 (1) | 2/3 (2) | 13/15 | 14/15 |
| mfire_020 | event | smoke | outdoor_near | 0/3 (0) | 2/3 (2) | 13/15 | 13/15 |
| mfire_022 | event | smoke | outdoor_far | 1/3 (1) | 0/3 (0) | 15/15 | 13/15 |
| mfire_028 | event | smoke, flame | outdoor_near | 0/3 (2) | 0/3 (3) | 6/15 | 11/15 |
| fsfire_002 | no_event | other | indoor | 0/3 (0) | 0/3 (1) | 0/15 | 0/15 |
| fsfire_003 | no_event | other | outdoor_near | 0/3 (0) | 0/3 (0) | 0/15 | 0/15 |
| fsfire_005 | no_event | light | indoor | 0/3 (0) | 0/3 (0) | 0/15 | 0/15 |
| fsfire_006 | no_event | light | outdoor_near | 0/3 (0) | 0/3 (0) | – | – |
| fsfire_007 | no_event | other | outdoor_near | 0/3 (0) | 0/3 (0) | – | – |
| fsfire_008 | no_event | cloud | outdoor_far | 0/3 (0) | 0/3 (0) | 0/15 | 0/15 |
| kmu_003 | no_event | other | indoor | 0/3 (0) | 0/3 (0) | 1/15 | 1/15 |
| kmu_005 | no_event | light | outdoor_near | 0/3 (0) | 0/3 (0) | 4/15 | 9/15 |
| kmu_006 | no_event | other | indoor | 1/3 (1) | 1/3 (1) | 0/15 | 0/15 |
| kmu_007 | no_event | cloud | outdoor_far | 0/3 (0) | 0/3 (0) | 3/15 | 5/15 |
| kmu_008 | no_event | fog | outdoor_far | 2/3 (2) | 1/3 (1) | 15/15 | 13/15 |
| kmu_009 | no_event | fog | outdoor_far | 2/3 (2) | 0/3 (0) | 2/15 | 4/15 |
| kmu_010 | no_event | fog | outdoor_far | 0/3 (0) | 0/3 (0) | 1/15 | 7/15 |
| kmu_011 | no_event | cloud | outdoor_far | 0/3 (0) | 0/3 (0) | 0/15 | 0/15 |
| kmu_012 | no_event | cloud | outdoor_far | 0/3 (0) | 0/3 (0) | 3/15 | 3/15 |
| mfire_024 | no_event | other | indoor | 0/3 (0) | 0/3 (0) | 2/15 | 2/15 |
| mfire_025 | no_event | other | indoor | 0/3 (0) | 0/3 (0) | 2/15 | 0/15 |
| kmu_004 | unclear | cloud | outdoor_far | 0/3 (0) | 1/3 (1) | 10/15 | 11/15 |
| mfire_009 | unclear | – | outdoor_near | 0/3 (0) | 0/3 (0) | 0/15 | 0/15 |
| mfire_013 | unclear | – | outdoor_far | 3/3 (3) | 1/3 (1) | 11/15 | 12/15 |
| mfire_014 | unclear | – | outdoor_far | 1/3 (1) | 1/3 (1) | 0/15 | 5/15 |
| mfire_015 | unclear | cloud | outdoor_far | 3/3 (3) | 3/3 (3) | 13/15 | 12/15 |

Videos on which at least one model of the kind raises an alarm:

- event: A 8/16, B 8/16, C 11/15, D 12/15
- no_event: A 3/17, B 2/17, C 9/15, D 8/15
- unclear: A 3/5, B 4/5, C 3/5, D 4/5
