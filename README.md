# Neçəyə

Used car price estimation for Azerbaijan. Enter the car's details and get an
estimated price, a price range, and a cheap / normal / expensive verdict.

**Status:** in progress

## Data

[vrashad/turbo_az](https://huggingface.co/datasets/vrashad/turbo_az):
about 50,800 turbo.az listings from spring 2024, licensed CC BY-NC 4.0.
The data is not stored in this repository.

## Limitations

- Prices are asking prices, not final sale prices.
- The data is from 2024 and does not reflect current prices.
- The dataset has no mileage column, and a correct mileage could be read from the
  text of only about 1.5% of listings.