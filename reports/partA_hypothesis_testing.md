TEST 1: SHAPIRO-WILK NORMALITY TEST
-----------------------------------

Clear weather:
Sample size: 500
W statistic: 0.9658234931559216
P-value: 2.1746674861552696e-09

Rain weather:
Sample size: 500
W statistic: 0.9823438119177327
P-value: 9.23173873696501e-06

Interpretation:
Clear weather: Reject H0. Evidence against normality.
Rain weather: Reject H0. Evidence against normality.

TYPE I AND TYPE II ERRORS – TEST 1
Type I Error: Rejecting H0 when it is actually true. We conclude that delivery times are non-normal when they are actually normally distributed.
Type II Error: Failing to reject H0 when it is actually false. We fail to detect that delivery times are non-normal when they are actually non-normal.


TEST 2: MANN-WHITNEY U TEST
----------------------------
Clear weather observations: 6759
Rain weather observations: 2053
U statistic: 5216525.0
P-value: 3.269917044535404e-65
Significance level: 0.05
Decision: Reject H0.
Business conclusion: Delivery-time distributions differ significantly between clear and rainy weather.


TEST 3: CITY-WISE NORMALITY CHECK
----------------------------------

Bengaluru
Sample size: 500
W statistic: 0.9673061458963932
P-value: 4.114129826670593e-09
Normality decision: Reject H0

Mumbai
Sample size: 500
W statistic: 0.9756178440534161
P-value: 2.1119288614749346e-07
Normality decision: Reject H0

Delhi
Sample size: 500
W statistic: 0.972355657067042
P-value: 4.151173015730423e-08
Normality decision: Reject H0

Hyderabad
Sample size: 500
W statistic: 0.9827341339998874
P-value: 1.1738305253676628e-05
Normality decision: Reject H0

Pune
Sample size: 500
W statistic: 0.9600629934812338
P-value: 2.122223943072007e-10
Normality decision: Reject H0


CITY-WISE COMPARISON TEST
--------------------------
Selected test: Kruskal-Wallis
Test statistic: 2.9935915756694977
P-value: 0.5588984070362503
Significance level: 0.05
Decision: Fail to reject H0.
Business conclusion: No statistically significant difference was detected across the five cities.


TEST 4: CHI-SQUARE TEST OF INDEPENDENCE
----------------------------------------

Observed frequency table:
cancelled        0    1
payment_mode           
card          1841   96
cod           1574  247
upi           4653  245
wallet         874   38

Expected frequency table:
cancelled           0       1
payment_mode                 
card          1810.27  126.73
cod           1701.86  119.14
upi           4577.54  320.46
wallet         852.33   59.67

Chi-square statistic: 182.22491195400076
Degrees of freedom: 3
P-value: 2.9172325184655287e-39
Significance level: 0.05
Decision: Reject H0.
Business conclusion: Payment mode and cancellation are statistically associated.

TEST 5: 95% CONFIDENCE INTERVAL
Sample size: 9568
Mean delivery time: 53.91660744147157
Standard deviation: 14.557476799572802
Standard error: 0.14882487392530097
Margin of error: 0.2916967528935899
Lower bound: 53.62491068857798
Upper bound: 54.20830419436516
95% Confidence Interval: (53.62, 54.21) minutes
Interpretation: We are 95% confident that the population mean delivery time lies between 53.62 and 54.21 minutes.
