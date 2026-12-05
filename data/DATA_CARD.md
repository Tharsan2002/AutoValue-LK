# Sri Lankan vehicle listing prices

Candidate source: [Prasad Nirmal on Kaggle](https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset).
Supplied CSV SHA-256: 4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB.
The Sri Lankan towns in the CSV support the local context. The byte-for-byte
relationship to the Kaggle download and redistribution licence are unverified.

There are 9,788 original rows and 9,770 distinct rows after dropping 18 exact
duplicates. Observed dates span 2024-12-03 through 2025-02-05.

| Cleaned column | Type | Description |
| --- | --- | --- |
| brand, model | text | Uppercased manufacturer and model |
| manufacturing_year | integer | Calendar year of manufacture |
| engine_capacity | float | Displacement in cc |
| mileage | float | Recorded odometer in km |
| transmission, fuel_type | text | Gearbox and fuel categories |
| town | text | Listing town |
| listing_date | date | Recorded listing date |
| leasing, condition | text | Source financing and condition labels |
| air_condition, power_steering, power_mirror, power_window | text | Availability indicators |
| price | float | Positive advertised price in unspecified source units by default |

The index is omitted. The cleaning command normalizes whitespace and category
case, parses numbers and dates, validates required model inputs and price, and
removes exact duplicates. High valid prices are retained. The source mileage
is discretized in 11,000 km increments. The NEW label occurs with high mileage.
Rare models and a short date window limit transfer to other regions or periods.
The target describes historical asking prices.

Run `python -m ml.preprocessing` to regenerate the local CSV and audit. Add
`--price-multiplier` only when its value is confirmed by the source. If the source
permits derivative redistribution, create a Kaggle dataset, upload the cleaned
CSV and this card, attribute the source, select compatible licence terms, then
verify the public link and record it in the README.

