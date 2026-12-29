# Dhaka Apartment Rent Prediction

Predicts the monthly rent of an apartment in Dhaka from its neighbourhood, size, bedrooms and bathrooms. Built with scikit-learn and XGBoost on about 15,000 cleaned rental listings.

Notebook with all outputs: [Notebook](https://www.kaggle.com/code/casualmahir/dhaka-apartment-rent-prediction)

## Result

| Model | Median % error | MAE (taka) |
|---|---|---|
| Baseline: median rent of the neighbourhood | 21.1% | 6,682 |
| **XGBoost (final model)** | **9.5%** | **3,276** |

These are scores on a test set that was locked until the end. 82% of test listings were predicted within 20% of the real rent. The cross-validation score (9.8%) matched the test score, so the settings were not overfitted to the validation folds.

Example estimates from the final model:

- Mirpur, Block D, 900 sqft, 2 bed, 2 bath: about 14,700 taka per month
- Gulshan 1, 2,200 sqft, 3 bed, 3 bath: about 71,200 taka per month

## What I found

- **The model halves the baseline error.** Most of the gain comes from using size, bedrooms and bathrooms together with the neighbourhood. Without the finer `sub_area` (for example "Block D, Section 12") the error is already 11.0%. With it, 9.8%.
- **It works best for places it has seen.** On sub-areas it has never seen, the error rises to 14.7%. A new sub-area is the realistic weak spot.
- **Extra features did not help.** Area per bedroom, bathrooms per bedroom and total rooms made the score slightly worse (9.9% against 9.8%), so I kept the simpler model.
- **Tuning did not matter.** Five XGBoost settings scored within about 1.5% of each other, so the limit comes from the data (only four columns), not from the model settings.
- **Where it is wrong.** Error is lowest for small flats (8.3% under 720 sqft) and highest for the largest quarter (11.6%). Dhanmondi was the hardest neighbourhood (13.4%).
- **What drives rent.** Size matters most, then location. Bedrooms and bathrooms add little once size is known (permutation importance and partial dependence plots, in the notebook).

## Method

1. **Cleaning.** Price ("20 Thousand") and area ("1,600 sqft") were text and were converted to numbers. The neighbourhood was taken from the location text. 13,541 of 28,800 rows were exact duplicates and were removed, because a repeated row could land in both train and test and inflate the score. Two rows with a rent per sqft more than 5x their neighbourhood's median were dropped as likely typos. Neighbourhoods with fewer than 30 listings became "Other". 15,257 rows remained.
2. **Split.** 80% train and 20% test, and the test set was not used until the end.
3. **Features.** One-hot encoded neighbourhood, target-encoded sub-area (fit inside the cross-validation pipeline, so no leakage), area, bedrooms and bathrooms. The model predicts log(rent) because rents are heavily skewed.
4. **Comparison.** 5-fold cross-validation on the training data only, for the baseline, XGBoost and a random forest.

## Limits

- The data has only four columns. There is no floor, building age, furnishing or amenities, so some error cannot be removed.
- These are asking rents from listings, not the rents people finally pay, and there is no listing date.
- Without a listing ID, repeated listings and identical flats in one building cannot be told apart, so removing exact duplicates was the cautious choice.
- Luxury areas (Gulshan, Baridhara) have few listings, so estimates there are less reliable.

## Files

- `dhaka_rent_prediction.py`: the full pipeline, from cleaning to the final test score.

The code runs in a Kaggle notebook with the dataset attached. The data is not included in this repo.

## Data

[House Rent in Dhaka City](https://www.kaggle.com/datasets/taeefnajib/house-rent-in-dhaka-city) by taeefnajib on Kaggle, scraped from bproperty.com. Licence CC BY-NC 4.0, so it is non-commercial use only. This project is for learning and a portfolio.

Part of my [mobile-first AI/ML roadmap](https://github.com/casualmahir/mobile-ai-roadmap).
