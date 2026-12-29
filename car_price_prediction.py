"""Used Car Price Prediction using Stacking Regressor
Author: Adrija Kundu, 5th Semester CSE
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Lasso, Ridge, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# Bright lavender / yellow / purple / violet theme
LAV, YEL, PUR, VIO, INK = '#B57EDC', '#FFD60A', '#7B2CBF', '#8F00FF', '#2D0A4E'
PALETTE = [PUR, YEL, LAV, VIO, '#FFEA70', '#D4B2F5']
CMAP = LinearSegmentedColormap.from_list('violet_yellow', [VIO, '#F4ECFF', YEL])
sns.set_theme(style='whitegrid', palette=PALETTE, rc={
    'figure.facecolor': '#FFFFFF', 'axes.facecolor': '#F8F2FF', 'grid.color': '#E3D1F7',
    'axes.edgecolor': LAV, 'axes.titleweight': 'bold', 'axes.titlecolor': INK,
    'axes.labelcolor': INK, 'text.color': INK, 'figure.dpi': 90})
lakh = FuncFormatter(lambda v, _: f'{v/1e5:,.0f}L')
RS = 42

df = pd.read_csv('cardekho_imputated.csv')
print(df.shape)
print(df.head())

df.info()

print(df.describe().T.round(2))

print('Missing values:', int(df.isnull().sum().sum()))
df = df.drop(columns=['Unnamed: 0', 'car_name'])   # index column; car_name = brand + model
print('Duplicate rows:', int(df.duplicated().sum()))
print('Rows with 0 seats:', int((df.seats == 0).sum()))
df = df.drop_duplicates().reset_index(drop=True)
df.loc[df.seats == 0, 'seats'] = int(df.seats.mode()[0])
print('Clean shape:', df.shape)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(df.selling_price, bins=60, color=PUR, ax=ax[0]); ax[0].xaxis.set_major_formatter(lakh)
ax[0].set_title('Selling price (₹ lakh)')
sns.histplot(np.log1p(df.selling_price), bins=60, color=YEL, edgecolor=PUR, ax=ax[1])
ax[1].set_title('log(1 + selling price)')
plt.tight_layout(); plt.show()
print('Skew raw: %.2f | skew log: %.2f' % (df.selling_price.skew(), np.log1p(df.selling_price).skew()))
print('Median ₹{:,.0f} | Mean ₹{:,.0f}'.format(df.selling_price.median(), df.selling_price.mean()))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for a, c in zip(ax, ['seller_type', 'fuel_type', 'transmission_type']):
    vc = df[c].value_counts()
    bars = a.bar(vc.index, vc.values, color=PALETTE[:len(vc)], edgecolor=PUR)
    a.bar_label(bars); a.set_title(c); a.tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
for a, c, col in zip(ax, ['brand', 'model'], [PUR, LAV]):
    vc = df[c].value_counts().head(15)
    a.barh(vc.index[::-1], vc.values[::-1], color=col); a.set_title(f'Top 15 {c}s by listings')
plt.tight_layout(); plt.show()
print('Share of top 2 brands: %.1f%%' % (100 * df.brand.value_counts().head(2).sum() / len(df)))

nums = ['vehicle_age', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for i, (a, c) in enumerate(zip(ax.ravel(), nums)):
    data = df[c] if c != 'km_driven' else df[c].clip(upper=200000)
    sns.histplot(data, bins=25, ax=a, color=[PUR, YEL, LAV, VIO, PUR, YEL][i])
    a.set_title(c + (' (clipped at 2 lakh)' if c == 'km_driven' else ''))
plt.tight_layout(); plt.show()

age = df[df.vehicle_age <= 15].groupby('vehicle_age').selling_price.agg(['median', 'count'])
plt.figure(figsize=(12, 4.5))
plt.plot(age.index, age['median'], marker='o', lw=3, color=PUR, markerfacecolor=YEL, markersize=10)
plt.fill_between(age.index, age['median'], color=LAV, alpha=.3)
plt.gca().yaxis.set_major_formatter(lakh); plt.xlabel('Vehicle age (years)'); plt.ylabel('Median price')
plt.title('Depreciation curve'); plt.show()
print(age.T)

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].scatter(df.max_power, df.selling_price, s=8, alpha=.35, color=VIO)
ax[1].scatter(df.km_driven.clip(upper=300000), df.selling_price, s=8, alpha=.35, color=PUR)
for a, t in zip(ax, ['max_power (BHP)', 'km_driven (clipped at 3 lakh)']):
    a.set_yscale('log'); a.yaxis.set_major_formatter(lakh); a.set_xlabel(t); a.set_title('Price vs ' + t)
plt.tight_layout(); plt.show()
print(df[['max_power', 'engine', 'vehicle_age', 'km_driven', 'mileage', 'selling_price']].corr(method='spearman')['selling_price'].round(2))

g = df.groupby('brand').selling_price.agg(['median', 'count']).query('count >= 30').sort_values('median')
plt.figure(figsize=(12, 7))
plt.barh(g.index, g['median'], color=[YEL if v > 15e5 else PUR for v in g['median']])
plt.xscale('log'); plt.xticks([3e5, 5e5, 1e6, 2e6, 3e6]); plt.gca().xaxis.set_major_formatter(lakh); plt.gca().xaxis.set_minor_formatter(FuncFormatter(lambda v, p: ''))
plt.title('Median price by brand (at least 30 listings, log scale)'); plt.show()
print(g.sort_values('median', ascending=False).head(8))

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a, c in zip(ax, ['transmission_type', 'fuel_type', 'seller_type']):
    sns.boxplot(data=df, x=c, y='selling_price', hue=c, legend=False, palette=PALETTE[:df[c].nunique()], ax=a, fliersize=1)
    a.set_yscale('log'); a.yaxis.set_major_formatter(lakh); a.set_title('Price by ' + c); a.tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.show()
for c in ['transmission_type', 'fuel_type', 'seller_type']:
    print(df.groupby(c).selling_price.median(), '\n')

plt.figure(figsize=(9, 6))
sns.heatmap(df.select_dtypes('number').corr(), annot=True, fmt='.2f', cmap=CMAP, center=0, linewidths=1)
plt.title('Correlation between numerical features'); plt.show()

X, y = df.drop(columns='selling_price'), df.selling_price
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RS)

def make_prep():
    return ColumnTransformer([
        ('target', Pipeline([('te', TargetEncoder(target_type='continuous', random_state=RS)),
                             ('sc', StandardScaler())]), ['brand', 'model']),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         ['seller_type', 'fuel_type', 'transmission_type']),
        ('num', StandardScaler(), nums)])

def evaluate(true, pred):
    return {'MAE': mean_absolute_error(true, pred),
            'RMSE': np.sqrt(mean_squared_error(true, pred)),
            'R2': r2_score(true, pred)}
print(X_train.shape, X_test.shape)

X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=RS)
models = {'Mean (dummy)': DummyRegressor(), 'Linear Regression': LinearRegression(), 'Lasso': Lasso(),
          'Ridge': Ridge(), 'KNN': KNeighborsRegressor(), 'Decision Tree': DecisionTreeRegressor(random_state=RS),
          'Random Forest': RandomForestRegressor(random_state=RS),
          'Gradient Boosting': GradientBoostingRegressor(random_state=RS), 'XGBoost': XGBRegressor(random_state=RS)}
rows = {}
for name, m in models.items():
    p = Pipeline([('prep', make_prep()), ('model', m)]).fit(X_fit, y_fit)
    tr, va = evaluate(y_fit, p.predict(X_fit)), evaluate(y_val, p.predict(X_val))
    rows[name] = {'Train R2': tr['R2'], 'Val R2': va['R2'], 'Val MAE': va['MAE'], 'Val RMSE': va['RMSE']}
base = pd.DataFrame(rows).T.sort_values('Val R2', ascending=False)
print(base.round(3))

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
b = base.drop('Mean (dummy)')
b[['Train R2', 'Val R2']].plot.barh(ax=ax[0], color=[LAV, PUR], title='R² (higher is better)')
b['Val MAE'].plot.barh(ax=ax[1], color=YEL, edgecolor=PUR, title='Validation MAE ₹ (lower is better)')
b['Val RMSE'].plot.barh(ax=ax[2], color=VIO, title='Validation RMSE ₹ (lower is better)')
plt.tight_layout(); plt.show()

RUN_TUNING = False
params = {'rf': dict(n_estimators=300, max_depth=15, max_features=7),
          'gb': dict(n_estimators=100, max_depth=5, min_samples_split=20, subsample=0.8, learning_rate=0.1),
          'xgb': dict(n_estimators=500, max_depth=3, learning_rate=0.2, colsample_bytree=0.7, reg_alpha=0.1)}
classes = {'rf': RandomForestRegressor, 'gb': GradientBoostingRegressor, 'xgb': XGBRegressor}

if RUN_TUNING:
    grids = {'rf': {'n_estimators': [100, 300, 500], 'max_depth': [8, 15, None], 'max_features': ['sqrt', 5, 7]},
             'gb': {'n_estimators': [100, 200, 500], 'max_depth': [3, 5, 8], 'learning_rate': [.01, .05, .1], 'subsample': [.8, 1]},
             'xgb': {'n_estimators': [100, 200, 500], 'max_depth': [3, 5, 7], 'learning_rate': [.05, .1, .2], 'colsample_bytree': [.5, .7, .9]}}
    Xt = make_prep().fit_transform(X_train, y_train)
    for k in params:
        params[k] = RandomizedSearchCV(classes[k](random_state=RS), grids[k], n_iter=10, cv=3, random_state=RS).fit(Xt, y_train).best_params_

def make_stack(log_target):
    est = [(k, classes[k](random_state=RS, **params[k])) for k in params]
    model = Pipeline([('prep', make_prep()),
                      ('stack', StackingRegressor(est, final_estimator=RidgeCV(), cv=5))])
    return TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1) if log_target else model

exp = {}
for label, flag in [('Stacking (raw price)', False), ('Stacking (log price)', True)]:
    exp[label] = evaluate(y_val, make_stack(flag).fit(X_fit, y_fit).predict(X_val))
exp = pd.DataFrame(exp).T
use_log = exp.MAE.idxmin() == 'Stacking (log price)'   # choose by typical rupee error
print('Selected:', exp.MAE.idxmin())
print(exp.round(3))

final = make_stack(use_log).fit(X_train, y_train)
results = {}
for k in params:
    m = Pipeline([('prep', make_prep()), ('model', classes[k](random_state=RS, **params[k]))])
    if use_log: m = TransformedTargetRegressor(m, func=np.log1p, inverse_func=np.expm1)
    results[k.upper()] = evaluate(y_test, m.fit(X_train, y_train).predict(X_test))
pred = final.predict(X_test)
results['STACKING'] = evaluate(y_test, pred)
results = pd.DataFrame(results).T
train_scores = evaluate(y_train, final.predict(X_train))
print('Stacking train R2: %.4f | test R2: %.4f' % (train_scores['R2'], results.loc['STACKING', 'R2']))
print(results.round(3))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, c in zip(ax, ['R2', 'MAE', 'RMSE']):
    bars = a.bar(results.index, results[c], color=[LAV, LAV, LAV, YEL], edgecolor=PUR, linewidth=1.5)
    a.bar_label(bars, fmt='%.3f' if c == 'R2' else '{:,.0f}', fontsize=9); a.set_title('Test ' + c)
    a.margins(y=.12)
plt.tight_layout(); plt.show()
inner = final.regressor_ if use_log else final
weights = pd.Series(inner.named_steps['stack'].final_estimator_.coef_, index=['RF', 'GB', 'XGB'])
plt.figure(figsize=(6, 3.5)); weights.plot.bar(color=[PUR, YEL, VIO], rot=0)
plt.title('Ridge meta-model weights'); plt.show()
print(weights.round(3))

res = y_test - pred
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].scatter(y_test, pred, s=9, alpha=.4, color=VIO)
lim = [y_test.min(), y_test.max()]; ax[0].plot(lim, lim, color=YEL, lw=3)
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].xaxis.set_major_formatter(lakh); ax[0].yaxis.set_major_formatter(lakh)
ax[0].set_title('Actual vs predicted'); ax[0].set_xlabel('Actual'); ax[0].set_ylabel('Predicted')
ax[1].scatter(pred, res, s=9, alpha=.4, color=PUR); ax[1].axhline(0, color=YEL, lw=3)
ax[1].set_xscale('log'); ax[1].xaxis.set_major_formatter(lakh); ax[1].yaxis.set_major_formatter(lakh)
ax[1].set_title('Residuals vs predicted')
pct = 100 * res.abs() / y_test
sns.histplot(pct.clip(upper=80), bins=40, color=LAV, ax=ax[2]); ax[2].axvline(pct.median(), color=VIO, lw=3)
ax[2].set_title('Absolute % error (clipped at 80)')
plt.tight_layout(); plt.show()
print('Median %% error: %.1f | within 10%%: %.1f%% | within 20%%: %.1f%%' % (pct.median(), (pct <= 10).mean()*100, (pct <= 20).mean()*100))

seg = pd.cut(y_test, [0, 3e5, 6e5, 10e5, 20e5, np.inf], labels=['<3L', '3-6L', '6-10L', '10-20L', '>20L'])
s = pd.DataFrame({'segment': seg, 'abs_err': res.abs(), 'pct_err': pct}).groupby('segment', observed=True).agg(
    cars=('abs_err', 'size'), MAE=('abs_err', 'mean'), median_pct=('pct_err', 'median'))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(s.index, s.MAE, color=PUR); ax[0].set_title('MAE by segment (₹)'); ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
ax[1].bar(s.index, s.median_pct, color=YEL, edgecolor=PUR); ax[1].set_title('Median % error by segment')
plt.tight_layout(); plt.show()
print(s.round(1))

pi = permutation_importance(final, X_test, y_test, n_repeats=3, random_state=RS, scoring='r2')
imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values()
plt.figure(figsize=(10, 5.5))
plt.barh(imp.index, imp.values, color=[YEL if v >= imp.nlargest(3).min() else PUR for v in imp])
plt.title('Permutation importance of the stacking model (drop in test R²)'); plt.show()
print(imp.sort_values(ascending=False).round(4))

joblib.dump(final, 'car_price_model.pkl', compress=3)
model = joblib.load('car_price_model.pkl')

def predict_car_price(car):
    missing = [c for c in X.columns if c not in car]
    if missing:
        raise ValueError(f'Missing fields: {missing}')
    if not ((X_train.brand == car['brand']) & (X_train.model == car['model'])).any():
        print(f"Warning: {car['brand']} {car['model']} was not seen in training; estimate is less reliable.")
    return float(model.predict(pd.DataFrame([car])[X.columns])[0])

def car(brand, model_, age, km, mileage, engine, power, seats, seller, fuel, gear):
    return dict(brand=brand, model=model_, vehicle_age=age, km_driven=km, seller_type=seller, fuel_type=fuel,
                transmission_type=gear, mileage=mileage, engine=engine, max_power=power, seats=seats)

samples = [car('Maruti', 'Swift', 5, 40000, 20.0, 1197, 81.8, 5, 'Individual', 'Petrol', 'Manual'),
           car('Hyundai', 'i20', 3, 30000, 18.6, 1197, 82.0, 5, 'Dealer', 'Petrol', 'Manual'),
           car('Mahindra', 'XUV500', 6, 70000, 15.1, 2179, 140.0, 7, 'Dealer', 'Diesel', 'Manual'),
           car('BMW', '5', 5, 45000, 18.1, 1995, 188.0, 5, 'Dealer', 'Diesel', 'Automatic')]
out = pd.DataFrame([{'car': f"{c['brand']} {c['model']}", 'age': c['vehicle_age'], 'km': c['km_driven'],
                     'predicted_price': round(predict_car_price(c))} for c in samples])
band = pct.median() / 100
out['typical_low'] = (out.predicted_price * (1 - band)).round().astype(int)
out['typical_high'] = (out.predicted_price * (1 + band)).round().astype(int)
print(out)
