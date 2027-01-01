# What drives asking rents in Dhaka?

This project uses 3,581 distinct rental listings to estimate how much of Dhaka's asking rent depends on the home and how much on its location, and what share of the listed homes is affordable at different incomes.

Personal practice project applying methods from MS coursework at East West University: Regression Analysis, Multivariate Statistical Analysis and Machine Learning.

## Main findings

1. Size and rooms explain about 50% of the variation in log rent and area explains about 40%. The remaining 10% is unexplained.
2. Gulshan, Banani and Baridhara cost more than twice the average for homes of the same size and rooms. Mirpur is about 22% below average and Dakshin Khan about 28% below.
3. At 30% of income, a household on the average urban income can afford about 13% of the listed homes, and 2% of those with three or more bedrooms.
4. Repeated adverts make the prediction error look smaller than it is. The typical error of a random forest is 10% with repeats left in, 14% on distinct homes and 21% in areas left out of training.

![Share of rent variation](figures/variance.png)
![Area rent gaps](figures/area_premiums.png)
![Map of rent gaps](figures/rent_map.png)
![Size and rent](figures/size_and_rent.png)
![Affordability](figures/affordability.png)
![Affordability by area](figures/affordability_heatmap.png)
![Prediction tests](figures/prediction.png)
![Submarkets](figures/submarkets.png)

## Data

[Property Listing Data in Bangladesh](https://www.kaggle.com/datasets/ijajdatanerd/property-listing-data-in-bangladesh) (CC0), collected from bproperty.com. It has 7,557 listings, last updated between March 2020 and February 2023.

| Step | Listings left |
|---|---|
| All listings | 7,557 |
| Dhaka flats and duplexes with a named area, without offices or one impossible rent | 5,301 |
| One listing for each match on address, size, bedrooms, bathrooms and rent | 3,581 |

Some matches are probably different flats in one building. The variance result barely changes when all 5,301 adverts are used.

The map uses thana boundaries from the [U.S. Census Bureau](https://data.humdata.org/dataset/bangladesh-subnational-boundaries-and-tabular-data) (CC BY). They date from 2011, so Banani, Bhatara and other newer thanas are not separate. `src/map_units.py` lists how each listing area was matched, by name and local geography. The map covers 3,443 of the 3,581 homes. The rest, including the DOHS areas, do not fit one thana.

## Methods

| Topic | Method |
|---|---|
| Value of each feature | Hedonic regression on log rent, with area effects and errors clustered by area |
| Share of home and area | R² split averaged over both orders (Shapley) |
| Differences between areas | Area effects compared with the average listing |
| Size effect at different rent levels | Quantile regression |
| Groups of similar areas | PCA and k-means on area summaries |
| Rent prediction | Ridge, random forest and gradient boosting under five tests |
| Affordability | Share of listings at or below 30% of income |

More results:

- With area held fixed, a home 10% larger asks about 9% more rent. The size effect is weaker for cheaper homes (0.72 at the 10th percentile) than costly ones (0.97 at the 90th).
- An extra bedroom in the same floor area adds nothing. Rent is about 3% lower.
- About 60% of the rent differences left after size and rooms lie between areas, not within them (multilevel model).
- The plain linear model is close to gradient boosting: 14% against 13% typical error on distinct homes.

## Checks

- Last 12 months only: the split is 51% home and 40% area.
- Without Gulshan, Banani and Baridhara: the area share falls to 28%, so those three areas account for part of the main result.
- Homes of 1,000 to 1,600 sq ft only: areas keep a similar order. Gulshan, Banani and Baridhara have fewer than 10 such homes each, so their gaps mostly describe large flats.
- Submarkets: two groups score slightly better than three (silhouette 0.56 and 0.53). Three are shown because they separate the middle tier. The groups are descriptive.

## Limits

- The data are asking rents. Rents actually paid are not recorded.
- The listings come from one website and miss most informal and slum housing.
- Building age, floor, lift, parking and gas are not recorded, so area gaps include building quality. The estimates are associations and do not show cause.
- The file is one snapshot. Older adverts appear only if they were still online, so it cannot show rent growth or the effect of the metro.
- On the map, 15 of Turag's 40 homes are in one public project, the Rajuk Uttara Apartment Project, which pulls its figure down. Thanas with fewer than 15 homes are hatched. Lalbagh, Uttar Khan and Kalabagan have fewer than 20 listings each.
- The income is the [2022 national urban mean](https://file-khulna.portal.gov.bd/uploads/3eaa290c-fbed-454c-8f7d-3512306d5e45//659/23d/0c1/65923d0c15851326838909.pdf) (HIES), not a Dhaka figure.

## Notebooks

Five [notebooks](notebooks/README.md) work through the same data. The statistical methods follow *An Introduction to Statistical Learning with Python* (James and others, 2023).

## Run it

```bash
pip install -r requirements.txt
python src/clean.py
python src/analysis.py
python src/figures.py
```
