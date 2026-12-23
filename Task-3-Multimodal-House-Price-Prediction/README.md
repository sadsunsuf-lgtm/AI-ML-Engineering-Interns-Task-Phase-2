# Task 3: House prices from photos and numbers

Predicts the price of a house from its bedrooms, bathrooms, area and front photo. A small CNN reads the photo, another small network reads the numbers, and a last part joins both into one price.

## Do the photos help?

No, not in this test. The same network was trained with only the numbers, only the photo, and both. Each version was trained 3 times on 401 houses and tested on 134 others.

| Model | Average error (MAE) |
| :--- | ---: |
| Always the average price | $328,195 |
| Numbers only | **$282,633** |
| Photo only | $360,040 |
| Numbers and photo | $334,913 |

About 400 small photos are too few to train a CNN from nothing. The next thing to try is a network that already knows images, such as MobileNet.

## Try it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Enter the details, add a front photo and press "Estimate the price". The page uses the model with numbers and photo, from the first training run. Its own average error is about $381,000, so treat its estimates as a demo and not as real prices.

## Train it again

Open `Task3_Multimodal_Housing_Price_Prediction.ipynb` and run all cells. It downloads the [Houses dataset](https://github.com/emanhamed/Houses-dataset) (Ahmed and Moustafa, 2016) itself. Training took about 4 minutes on a normal processor.

## Files

- `multimodal_house_model.keras`: the trained model with numbers and photo.
- `scaling.json`: the lowest and highest values of the training houses, which the app needs to prepare its inputs.
- The PDF is an export of the first version of the notebook.
