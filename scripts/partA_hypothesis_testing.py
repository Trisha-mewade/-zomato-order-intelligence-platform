
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

# Load imputed training data only
train = pd.read_csv("data/train_imputed.csv")

ALPHA = 0.05
RANDOM_STATE = 42

# --------------------------------------------------
# TEST 1: SHAPIRO-WILK NORMALITY TEST
# --------------------------------------------------

# Select delivery times for clear and rainy weather
clear_delivery = train.loc[
    train["weather"] == "clear",
    "delivery_time_min"
]

rain_delivery = train.loc[
    train["weather"] == "rain",
    "delivery_time_min"
]

# Take reproducible random samples of 500 observations
clear_sample = clear_delivery.sample(
    n=500,
    random_state=RANDOM_STATE
)

rain_sample = rain_delivery.sample(
    n=500,
    random_state=RANDOM_STATE
)

# Perform Shapiro-Wilk tests
clear_stat, clear_p = stats.shapiro(clear_sample)

rain_stat, rain_p = stats.shapiro(rain_sample)

# Display results
print("TEST 1: SHAPIRO-WILK NORMALITY TEST")
print("-----------------------------------")

print("\nClear weather:")
print("Sample size:", len(clear_sample))
print("W statistic:", clear_stat)
print("P-value:", clear_p)

print("\nRain weather:")
print("Sample size:", len(rain_sample))
print("W statistic:", rain_stat)
print("P-value:", rain_p)

# Interpret results
print("\nInterpretation:")

if clear_p < ALPHA:
    print("Clear weather: Reject H0. Evidence against normality.")
else:
    print("Clear weather: Fail to reject H0. Normality is not rejected.")

if rain_p < ALPHA:
    print("Rain weather: Reject H0. Evidence against normality.")
else:
    print("Rain weather: Fail to reject H0. Normality is not rejected.")

print("\nTYPE I AND TYPE II ERRORS – TEST 1")

print(
    "Type I Error: Rejecting H0 when it is actually true. "
    "We conclude that delivery times are non-normal "
    "when they are actually normally distributed."
)

print(
    "Type II Error: Failing to reject H0 when it is actually false. "
    "We fail to detect that delivery times are non-normal "
    "when they are actually non-normal."
)


# --------------------------------------------------
# TEST 2: MANN-WHITNEY U TEST
# --------------------------------------------------

# Use all available training observations for both groups
# (The 500-row samples were only for the normality test.)

clear_all = train.loc[
    train["weather"] == "clear",
    "delivery_time_min"
]

rain_all = train.loc[
    train["weather"] == "rain",
    "delivery_time_min"
]

# Perform two-sided Mann-Whitney U test
u_stat, u_p = stats.mannwhitneyu(
    clear_all,
    rain_all,
    alternative="two-sided"
)

# Display results
print("\n\nTEST 2: MANN-WHITNEY U TEST")
print("----------------------------")

print("Clear weather observations:", len(clear_all))
print("Rain weather observations:", len(rain_all))
print("U statistic:", u_stat)
print("P-value:", u_p)
print("Significance level:", ALPHA)

# Business interpretation
if u_p < ALPHA:
    print("Decision: Reject H0.")
    print(
        "Business conclusion: Delivery-time distributions "
        "differ significantly between clear and rainy weather."
    )
else:
    print("Decision: Fail to reject H0.")
    print(
        "Business conclusion: No statistically significant "
        "difference in delivery-time distributions was detected."
    )


# --------------------------------------------------
# TEST 3: COMPARE DELIVERY TIMES ACROSS FIVE CITIES
# --------------------------------------------------

cities = [
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
]

city_samples = {}
city_groups = {}

print("\n\nTEST 3: CITY-WISE NORMALITY CHECK")
print("----------------------------------")

# Check normality using a reproducible sample of 500 per city
for city in cities:
    values = train.loc[
        train["city"] == city,
        "delivery_time_min"
    ]

    city_groups[city] = values

    sample = values.sample(
        n=500,
        random_state=RANDOM_STATE
    )

    city_samples[city] = sample

    w_stat, p_value = stats.shapiro(sample)

    print(f"\n{city}")
    print("Sample size:", len(sample))
    print("W statistic:", w_stat)
    print("P-value:", p_value)

    if p_value < ALPHA:
        print("Normality decision: Reject H0")
    else:
        print("Normality decision: Fail to reject H0")


# Choose test based on normality results
all_cities_normal = all(
    stats.shapiro(sample).pvalue >= ALPHA
    for sample in city_samples.values()
)

print("\n\nCITY-WISE COMPARISON TEST")
print("--------------------------")

if all_cities_normal:
    # One-way ANOVA
    test_stat, test_p = stats.f_oneway(
        *city_groups.values()
    )

    test_name = "One-way ANOVA"

else:
    # Kruskal-Wallis test
    test_stat, test_p = stats.kruskal(
        *city_groups.values()
    )

    test_name = "Kruskal-Wallis"

print("Selected test:", test_name)
print("Test statistic:", test_stat)
print("P-value:", test_p)
print("Significance level:", ALPHA)

if test_p < ALPHA:
    print("Decision: Reject H0.")
    print(
        "Business conclusion: Delivery-time distributions "
        "differ significantly across the five cities."
    )
else:
    print("Decision: Fail to reject H0.")
    print(
        "Business conclusion: No statistically significant "
        "difference was detected across the five cities."
    )


# --------------------------------------------------
# TEST 4: CHI-SQUARE TEST OF INDEPENDENCE
# --------------------------------------------------

# Create observed frequency table
observed = pd.crosstab(
    train["payment_mode"],
    train["cancelled"]
)

# Perform Chi-square test
chi_stat, chi_p, degrees_freedom, expected = (
    stats.chi2_contingency(
        observed,
        correction=False
    )
)

# Convert expected frequencies into a DataFrame
expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\n\nTEST 4: CHI-SQUARE TEST OF INDEPENDENCE")
print("----------------------------------------")

print("\nObserved frequency table:")
print(observed)

print("\nExpected frequency table:")
print(expected_table.round(2))

print("\nChi-square statistic:", chi_stat)
print("Degrees of freedom:", degrees_freedom)
print("P-value:", chi_p)
print("Significance level:", ALPHA)

if chi_p < ALPHA:
    print("Decision: Reject H0.")
    print(
        "Business conclusion: Payment mode and cancellation "
        "are statistically associated."
    )
else:
    print("Decision: Fail to reject H0.")
    print(
        "Business conclusion: No statistically significant "
        "association between payment mode and cancellation was detected."
    )

# TEST 5: 95% CONFIDENCE INTERVAL

delivery_times = train["delivery_time_min"]

n = len(delivery_times)
mean_time = delivery_times.mean()
std_time = delivery_times.std(ddof=1)

standard_error = std_time / np.sqrt(n)
margin_of_error = 1.96 * standard_error

lower_bound = mean_time - margin_of_error
upper_bound = mean_time + margin_of_error

print("\nTEST 5: 95% CONFIDENCE INTERVAL")
print("Sample size:", n)
print("Mean delivery time:", mean_time)
print("Standard deviation:", std_time)
print("Standard error:", standard_error)
print("Margin of error:", margin_of_error)
print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)
print(
    f"95% Confidence Interval: "
    f"({lower_bound:.2f}, {upper_bound:.2f}) minutes"
)

if np.isfinite(lower_bound) and np.isfinite(upper_bound):
    print(
        "Interpretation: We are 95% confident that the "
        "population mean delivery time lies between "
        f"{lower_bound:.2f} and {upper_bound:.2f} minutes."
    )
else:
    print("Confidence interval could not be calculated.")