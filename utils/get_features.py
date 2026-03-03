import numpy as np
import pandas as pd


def get_features(num_cat_cols:int = 1 , num_non_cat_cols:int = 5,
                                 num_obs:int = 100):
    gen = np.random.default_rng(42)

    num_int_cols = int(np.floor(num_non_cat_cols*.3)) #No of features to have interger values
    num_float_cols = num_non_cat_cols - num_int_cols
    data_dict = {}
    for i in range(num_int_cols):
        low = gen.integers(0,500)
        high = gen.integers(501,1001)
        data_dict[f'i_{i+1}'] = gen.integers(low,high,size=num_obs) 
    
    for i in range(num_float_cols):
        low = gen.integers(0,50)
        high = gen.integers(51,101)
        data_dict[f'f_{i+1}'] = np.round(gen.uniform(low,high, size=num_obs),1)
    
    for i in range(num_cat_cols):
        low = gen.integers(0,4)
        high = gen.integers(5,11)
        data_dict[f'cat_{i}'] = gen.integers(low,high,size=num_obs)

    dataset = pd.DataFrame(data_dict)
    return dataset

def get_feature_binariy_classification(num_cat_cols:int = 1 , num_non_cat_cols:int = 5,
                                 num_obs:int = 100):
    gen = np.random.default_rng(42)

    dataset = get_features(num_cat_cols,num_non_cat_cols,num_obs)
    weights = gen.uniform(-2,2,size=dataset.shape[1])
    X = dataset.values
    X_scaled = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    z = X_scaled @ weights + gen.normal(0,1,size=dataset.shape[0])
    probs = 1 / (1 + np.exp(-z))
    dataset['target'] = (gen.uniform(0, 1, size=num_obs) < probs).astype(int)
    return dataset

