
### Synonym-trained model, full synonym box (reference: e1_bounds --region semantic --configs lse:IBP)

| problem | sentence | verdict | queries | min lower bound (α,β-CROWN) | min margin, PGD | wall s | α,β-CROWN s/query | reference α | reference s | own auto_LiRPA on Vehicle's queries |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | move into the green room while being sure to  | verified | 8 | 0.2036 | 0.2036 | 293 | 19.2 | 1 | 3.9 | verified, min lb 0.2036 |
| 1 | go into the yellow room and enter the green r | verified | 8 | 0.1643 | 0.1643 | 364 | 27.1 | 1 | 3.4 | verified, min lb 0.1643 |
| 2 | the robot moves through the blue room to get  | verified | 8 | 0.2607 | 0.2607 | 317 | 21.8 | 1 | 3.2 | verified, min lb 0.2607 |
| 3 | avoiding the red rectangle travel to the blue | verified | 6 | 0.8886 | 0.8886 | 313 | 23.8 | 1 | 2.0 | verified, min lb 0.8886 |
| 4 | robot c move to the yellow room and then move | verified | 8 | 0.1643 | 0.1643 | 318 | 21.5 | 1 | 3.3 | verified, min lb 0.1643 |
| 5 | go through either a red or yellow room to ent | verified | 9 | 1.052 | 1.0521 | 569 | 32.7 | 1 | 3.9 | verified, min lb 1.0521 |
| 6 | go to the green room only through the yellow  | verified | 8 | 0.1643 | 0.1643 | 385 | 29.4 | 1 | 3.3 | verified, min lb 0.1643 |
| 7 | go to the green room but avoid the red room | verified | 6 | 1.125 | 1.1246 | 362 | 31.2 | 1 | 2.0 | verified, min lb 1.1246 |
| 8 | go to the green room but do not go to yellow | verified | 6 | 0.6849 | 0.6849 | 378 | 34.7 | 1 | 2.1 | verified, min lb 0.6849 |
| 9 | get to the green area by avoiding the yellow  | verified | 6 | 0.6849 | 0.6849 | 346 | 29.7 | 1 | 1.9 | verified, min lb 0.6849 |
| 10 | go through red room to green room | verified | 9 | 0.7324 | 0.7324 | 497 | 37.7 | 1 | 4.1 | verified, min lb 0.7324 |
| 11 | go to the yellow room only through the blue r | verified | 8 | 0.1142 | 0.1142 | 327 | 22.5 | 1 | 3.2 | verified, min lb 0.1142 |
| 12 | go to the green room but avoid using the blue | verified | 6 | 0.08013 | 0.0801 | 312 | 23.8 | 1 | 2.0 | verified, min lb 0.0801 |
| 13 | go through the yellow or red room and enter t | verified | 9 | 1.052 | 1.0521 | 518 | 28.0 | 1 | 3.9 | verified, min lb 1.0521 |
| 14 | i want you to go into the green room | verified | 5 | 2.943 | 2.9429 | 196 | 31.5 | 1 | 2.0 | verified, min lb 2.9430 |
| 15 | go to the green room by first entering the ye | verified | 8 | 0.1643 | 0.1643 | 360 | 26.7 | 1 | 3.2 | verified, min lb 0.1643 |
| 16 | do not take the red room to reach the blue ro | verified | 6 | 0.8886 | 0.8886 | 374 | 32.7 | 1 | 2.0 | verified, min lb 0.8886 |
| 17 | pass thru either the green or yellow box to g | verified | 9 | 0.4131 | 0.4131 | 545 | 32.4 | 1 | 3.9 | verified, min lb 0.4131 |
| 18 | go to the green room avoiding the red room | verified | 6 | 1.125 | 1.1246 | 358 | 29.8 | 1 | 1.9 | verified, min lb 1.1246 |
| 19 | get to the blue area by avoiding the red room | verified | 6 | 0.8886 | 0.8886 | 410 | 39.0 | 1 | 2.0 | verified, min lb 0.8886 |

### Synonym-trained model, synonym box x3

| problem | sentence | verdict | queries | min lower bound (α,β-CROWN) | min margin, PGD | wall s | α,β-CROWN s/query |
|---|---|---|---|---|---|---|---|
| 0 | move into the green room while being sure to  | falsified (cex decodes to a different formula) | 1 | - | -5.1706 | 109 | 2.0 |
| 3 | avoiding the red rectangle travel to the blue | unknown | 1 | -1.46e+06 | 1.6317 | 182 | 33.9 |
| 7 | go to the green room but avoid the red room | falsified (cex decodes to a different formula) | 1 | - | -4.6962 | 140 | 1.7 |
| 10 | go through red room to green room | unknown | 1 | -1.886e+06 | 2.4658 | 130 | 23.2 |
| 14 | i want you to go into the green room | unknown | 1 | -5.921e+05 | 2.9429 | 39 | 23.2 |

### Synonym-trained model, eps = 1 box on all command tokens

| problem | sentence | verdict | queries | min lower bound (α,β-CROWN) | min margin, PGD | wall s | α,β-CROWN s/query |
|---|---|---|---|---|---|---|---|
| 0 | move into the green room while being sure to  | falsified (cex decodes to a different formula) | 1 | - | -0.3828 | 113 | 1.7 |
| 3 | avoiding the red rectangle travel to the blue | falsified (cex decodes to a different formula) | 1 | - | -1.4706 | 143 | 1.9 |
| 7 | go to the green room but avoid the red room | falsified (cex decodes to a different formula) | 1 | - | -0.0413 | 147 | 1.9 |
| 10 | go through red room to green room | falsified (cex decodes to a different formula) | 1 | - | -0.2776 | 112 | 1.8 |
| 14 | i want you to go into the green room | falsified (cex decodes to a different formula) | 1 | - | -0.2465 | 18 | 1.7 |

### Vanilla model (runs/tiny/clean-up_novar), full synonym box (reference certified α in column)

| problem | sentence | verdict | queries | min lower bound (α,β-CROWN) | min margin, PGD | wall s | α,β-CROWN s/query | reference α | reference s |
|---|---|---|---|---|---|---|---|---|---|
| 0 | move to the blue room and move into the green | falsified (cex decodes to a different formula) | 1 | - | -11.0158 | 110 | 1.7 | 0.002847 | 70.4 |
| 2 | robot c move to the yellow room and then move | falsified (cex decodes to a different formula) | 1 | - | -5.8617 | 111 | 1.8 | 0.00244 | 84.6 |
| 8 | move to the pink room | falsified (cex decodes to a different formula) | 1 | - | -2.2465 | 19 | 1.7 | 0.004648 | 35.6 |
| 10 | go to the red area through green area | falsified (cex decodes to a different formula) | 1 | - | -8.6359 | 119 | 1.7 | 0.003367 | 64.3 |
| 14 | go to the blue room only and then the yellow  | falsified (cex decodes to a different formula) | 1 | - | -9.6254 | 119 | 2.5 | 0.004827 | 66.4 |

### Vanilla model, 0.002 x synonym box, CROWN + softmax complex

| problem | sentence | verdict | queries | min lower bound (α,β-CROWN) | min margin, PGD | wall s | α,β-CROWN s/query | reference α | reference s |
|---|---|---|---|---|---|---|---|---|---|
| 0 | move to the blue room and move into the green | verified | 8 | 5.822 | 6.3379 | 459 | 38.5 | 0.002847 | 70.4 |
| 2 | robot c move to the yellow room and then move | verified | 8 | 7.548 | 7.8769 | 485 | 41.6 | 0.00244 | 84.6 |
| 8 | move to the pink room | verified | 5 | 11.45 | 11.7113 | 259 | 44.5 | 0.004648 | 35.6 |
| 10 | go to the red area through green area | verified | 8 | 4.718 | 4.7529 | 448 | 37.6 | 0.003367 | 64.3 |
| 14 | go to the blue room only and then the yellow  | verified | 8 | 2.124 | 2.1447 | 549 | 49.5 | 0.004827 | 66.4 |
