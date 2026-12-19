import argparse
import yaml
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import time
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, GridSearchCV

import pandasCleanup as pc

from nba_api.stats.endpoints import draftcombinespotshooting 
from nba_api.stats.endpoints import draftcombinenonstationaryshooting 
from nba_api.stats.endpoints import draftcombinestats 
from nba_api.stats.endpoints import draftcombineplayeranthro 
from nba_api.stats.endpoints import leagueleaders

class NBAPrep:
	def __init__(self, configFile):
		with open(configFile, "r") as f:
			inputs = yaml.safe_load(f)

		nbaPrep = inputs['nbaPrep']
		mlPrep = inputs['mlPrep']

		self.config = nbaPrep['config']
		self.dfPlayers = nbaPrep['dfPlayers']
		self.draft = nbaPrep['draftYear']
		self.dropCols = nbaPrep['dropCols']
		self.evalSplit = mlPrep['evalSplit']
		self.joinCols = nbaPrep['joinCols']
		self.manualPlayerID = nbaPrep['manualPlayerID']
		self.measurementCols = nbaPrep['measurementCols']
		self.measurementColsFix = nbaPrep['measurementColsFix']
		self.nonStationaryShootingCols = nbaPrep['nonStationaryShootingCols']
		self.pooledSpots = nbaPrep['pooledSpots']
		self.spotShootingCols = nbaPrep['spotShootingCols']
		self.target = nbaPrep['target']
		self.trainSplit = mlPrep['trainSplit']
		self.testSplit = mlPrep['testSplit']
		self.xgbParams = mlPrep['xgbParamsGridSearch']
		self.years = nbaPrep['seasons']
	
	def players(self):
		# pulls total nba minutes played in 4-6 years after being drafted
		playersSum = pd.DataFrame()
		for i, draftClass in enumerate(self.years):
			print('Pulling data for the following years: ' + str(draftClass))
			players = pd.DataFrame()
			for year in draftClass:
				time.sleep(0.6)
				stats = leagueleaders.LeagueLeaders(
					season = year,
					season_type_all_star = self.config['season_type_all_star'],
					stat_category_abbreviation = self.config['stat_category_abbreviation'],
					per_mode48=self.config['per_Mode48']
				).get_data_frames()[0]
				players = pd.concat((players, stats)) 
			players = players.groupby(by=['PLAYER_ID', 'PLAYER'], as_index=False).sum()
			players['DRAFT_CLASS'] = self.draft[i]
			playersSum = pd.concat((playersSum, players))
		
		return playersSum

	def combine(self):
		measurements = pd.DataFrame()
		spotShooting = pd.DataFrame()
		nonStationaryShooting = pd.DataFrame()
		for year in self.draft: 
			print('Pulling data for ' + str(year) + ' draft' )
			m = draftcombinestats.DraftCombineStats(season_all_time = year).get_data_frames()[0]
			m['DRAFT_CLASS'] = year
			m = m[self.joinCols + self.measurementCols]
			
			time.sleep(0.6)
			s = draftcombinespotshooting.DraftCombineSpotShooting(season_year = year).get_data_frames()[0]
			s['DRAFT_CLASS'] = year
			s[self.spotShootingCols]=s[self.spotShootingCols].astype(float)
			s = s[self.joinCols + self.spotShootingCols]
			
			time.sleep(0.6)
			n = draftcombinenonstationaryshooting.DraftCombineNonStationaryShooting(season_year = year).get_data_frames()[0]
			n['DRAFT_CLASS'] = year
			n[self.nonStationaryShootingCols]=n[self.nonStationaryShootingCols].astype(float)
			n = n[self.joinCols + self.nonStationaryShootingCols]

			# time.sleep(0.6)
			measurements = pd.concat((measurements, m))
			spotShooting = pd.concat((spotShooting, s))
			nonStationaryShooting = pd.concat((nonStationaryShooting, n))

		draftPlayers = measurements.sort_values(by=self.joinCols, ascending=False)
		spotShootingTrunc = spotShooting[spotShooting[self.spotShootingCols].any(axis=1)].sort_values(by=self.joinCols, ascending=False)
		nonStationaryShootingTrunc = nonStationaryShooting[nonStationaryShooting[self.nonStationaryShootingCols].any(axis=1)].sort_values(by=self.joinCols, ascending=False)
		
		return draftPlayers, spotShootingTrunc, nonStationaryShootingTrunc

	def manualMatch(self, df, manualPlayerID):
		# Manually matches inconsistencies in PLAYER_ID
		
		fix_dict = manualPlayerID

		for final, inconsistency in fix_dict.items():
			for i in inconsistency:
				df.loc[df['PLAYER_ID'] == i, 'PLAYER_ID'] = int(final)				

		return df

	def merging(self, playersSum, draftPlayers, spotShootingTrunc, nonStationaryShootingTrunc):
		df = pd.merge(nonStationaryShootingTrunc, spotShootingTrunc, on=self.joinCols, how='outer')
		df = pd.merge(draftPlayers, df, on=self.joinCols, how='outer')
		df = self.manualMatch(df, self.manualPlayerID)
		df = pd.merge(df, playersSum[self.joinCols + [self.target]], on=self.joinCols, how='left').sort_values(by= self.target, ascending=False)

		df['MIN'] = df['MIN'].fillna(0)

		df = df.dropna(how='all', axis=1)
		df = df.sort_values(by=['PLAYER_ID', 'DRAFT_CLASS'])
		df = df.drop_duplicates(subset=['PLAYER_ID'], keep='last')

		return df

	def dropColumns(self, df, dropCols):
		# drop cols are selected from previous feature importance analyses
		df = df.drop(columns=dropCols, axis=1)

		return df

	def pooled_pct(self, df):
		for pooled_spot, spots, in self.pooledSpots.items():
			made = df[[f"{s}_MADE" for s in spots]].sum(axis=1, min_count=1)
			att  = df[[f"{s}_ATTEMPT" for s in spots]].sum(axis=1, min_count=1)
			df = df.loc[:, ~df.columns.str.startswith('temp_')]
			df = df.loc[:, ~df.columns.str.startswith(tuple(spots))]
			df[pooled_spot] = made / att
		return df 

	def editColumns(self, df):
		# create WINGSPAN_LESS_HEIGHT if both source columns exist
		if 'WINGSPAN' in df.columns and 'HEIGHT_W_SHOES' in df.columns:
			df['WINGSPAN_LESS_HEIGHT'] = df['WINGSPAN'] - df['HEIGHT_W_SHOES']

		return df

	def positions(self, df):
		# split players based on 'HEIGHT_W_SHOES'
		
		df_1 = df[df['HEIGHT_W_SHOES'] < 78]
		df_2 = df[(df['HEIGHT_W_SHOES'] >= 78) & (df['HEIGHT_W_SHOES'] < 82)]
		df_3 = df[df['HEIGHT_W_SHOES'] >= 82]

		dfList = [df_1, df_2, df_3]

		return dfList
'''
	def featureImportance(self, X_train, y_train):

		xgb_regressor = xgb.XGBRegressor(random_state=42)
		xgb_regressor.fit(X_train, y_train)

		xgb_feature_importances = xgb_regressor.feature_importances_
		xgb_feature_importance_df = pd.DataFrame({'Feature': X_train.columns, 'Importance': xgb_feature_importances})
		xgb_feature_importance_df = xgb_feature_importance_df.sort_values(by='Importance', ascending=False)
		print("XGBoost Feature Importance:")
		print(xgb_feature_importance_df)

		#lgb_regressor = lgb.LGBMRegressor(random_state=42)
		#lgb_regressor.fit(X_train, y_train)

		#lgb_feature_importances = lgb_regressor.feature_importances_
		#lgb_feature_importance_df = pd.DataFrame({'Feature': X_train.columns, 'Importance': lgb_feature_importances})
		#lgb_feature_importance_df = lgb_feature_importance_df.sort_values(by='Importance', ascending=False)
		#print("\nLightGBM Feature Importance:")
		#print(lgb_feature_importance_df)
		#import pdb; pdb.set_trace()

	def train(self, dfPlayers, X_trainList, y_trainList, X_testList, y_testList):
		model = xgb.XGBRegressor(tree_method='hist')
		# model = xgb.XGBRegressor()
		for i, position  in enumerate(['Guards', 'Forwards', 'Centers']):
			print('Performing grid search on ' + position)
			reg_cv = GridSearchCV(model, {
				'eta':self.xgbParams['params' + position]['eta'],
				'colsample_bytree':self.xgbParams['params' + position]['colsample_bytree'], 
				'gamma':self.xgbParams['params' + position]['gamma'],
				'max_depth':self.xgbParams['params' + position]['max_depth'],
				'min_child_weight':self.xgbParams['params' + position]['min_child_weight'], 
				'n_estimators':self.xgbParams['params' + position]['n_estimators'],
				'nthread':self.xgbParams['params' + position]['nthread'],
				'objective':self.xgbParams['params' + position]['objective'],
				'reg_alpha':self.xgbParams['params' + position]['reg_alpha'],
				'reg_lambda':self.xgbParams['params' + position]['reg_lambda'],
				'scale_pos_weight':self.xgbParams['params' + position]['scale_pos_weight'],
				'subsample':self.xgbParams['params' + position]['subsample'],
				'seed':self.xgbParams['params' + position]['seed'],
				})
			print("Training gridsearch")
			reg_cv.fit(X_trainList[i], y_trainList[i])
			# reg_cv.fit(X_trainList[i], y_trainList[i], eval_set=[()
			print(reg_cv.best_params_)
			model = xgb.XGBRegressor(**reg_cv.best_params_)
			model.fit(X_trainList[i], y_trainList[i])
			predictions = model.predict(X_testList[i])
			print("Predicting " + position)
			mse = mean_squared_error(y_testList[i], predictions)
			mae = mean_absolute_error(y_testList[i], predictions)
			print('mse: ' + str(mse) + ', mae: ' + str(mae))
			test = pd.DataFrame({'y_test':y_testList[i], 'predictions':predictions})
			merged = dfPlayers.merge(test, how='inner', left_index=True, right_index=True)
			merged['absDiff'] = abs(merged['y_test'] - merged['predictions'])
			merged = merged.sort_values(by='predictions', ascending=False)
'''
