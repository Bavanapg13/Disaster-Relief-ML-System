from data_preprocessing import load_and_preprocess

X,y,le,scaler,cols = load_and_preprocess('data/rainfall_by_districts_2019.csv','District')
print('done', X.shape, y.shape, cols[:3])
