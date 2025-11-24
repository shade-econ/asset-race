import tomllib, json
import pandas as pd
from pandas_datareader import data as pdr


def download_fred():
    with open("data/downloaded_data/FRED/fred.toml", "rb") as f:
        cfg = tomllib.load(f)

    data = {}

    for sid, meta in cfg.items():
        try:
            print(f"Downloading {sid} from FRED, start {meta['start']}")
            df = pdr.DataReader(sid, "fred", start=meta['start'])
            data[sid] = df[sid]
        except Exception as e:
            print(f"EXCEPTION {sid}: {e}")

    pd.DataFrame(data).to_csv("data/downloaded_data/FRED/fred_data.csv")


def download_un():
    un_prefix = 'https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/EXCEL_FILES/'
    un_data_fertility = un_prefix + '1_General/WPP2024_GEN_F01_DEMOGRAPHIC_INDICATORS_FULL.xlsx'
    un_data_mortality = un_prefix + '4_Mortality/WPP2024_MORT_F04_1_LIFE_TABLE_SURVIVORS_BOTH_SEXES.xlsx'
    un_data_population = un_prefix + '2_Population/WPP2024_POP_F01_1_POPULATION_SINGLE_AGE_BOTH_SEXES.xlsx'

    print('Downloading and processing UN fertility data...')
    fertility = process_un_fertility(un_data_fertility)
    fertility.to_csv('data/downloaded_data/UN/tfr.csv')

    print('Downloading and processing UN mortality data...')
    mortality = process_un_mortality(un_data_mortality)
    mortality.to_csv('data/downloaded_data/UN/mortality.csv', index_label='age')

    print('Downloading and processing UN population data...')
    population = process_un_population(un_data_population)
    for key in population:
        population[key].to_csv(f'data/downloaded_data/UN/pop_by_age_{key}.csv', index_label='age')


def process_un_fertility(filepath):
    sheets = ['Estimates', 'Medium variant', 'High variant', 'Low variant']
    dfs = pd.read_excel(filepath, sheet_name=sheets, skiprows=17, usecols='F,K,AA')
    names = ['hist', 'medium', 'high', 'low']
    data = {}
    for k, l in zip(dfs, names):
        df = dfs[k][dfs[k].iloc[:, 0] == 'USA']
        df = df.iloc[:, [1, 2]].set_index(df.columns[1])
        df.index = df.index.astype(int)
        data[l] = df
    # merge into single dataframe with columns low, medium, high and years 1950 to 2100
    years = range(1950, 2101)
    merged = pd.DataFrame(
        {s: data['hist'].iloc[:, 0].combine_first(data[s].iloc[:, 0])
        for s in ['low', 'medium', 'high']},
        index=years)
    return merged


def process_un_mortality(filepath):
    sheets = ['Estimates', 'Medium variant']
    dfs = pd.read_excel(filepath, sheet_name=sheets, skiprows=17, header=None, usecols='F,K,L:DH')
    life = pd.concat(dfs[s][dfs[s].iloc[:,0] == 'USA'] for s in sheets)
    assert list(life.iloc[:, 1]) == list(range(1950, 2101))
    life = life.iloc[:, 2:]
    life.columns = range(0, 101)
    life[101] = 0   # want certain death by age 100
    mortality = pd.DataFrame(1 - life.values[:, 1:102] / life.values[:, :101],
                            index=range(1950, 2101), columns=range(0, 101))
    return mortality.T.copy()


def process_un_population(filepath):
    sheets = ['Estimates', 'Medium variant', 'High variant', 'Low variant']
    dfs = pd.read_excel(filepath, sheet_name=sheets, skiprows=17, header=None, usecols='F,K,L:DH')

    def prep(df):
        df = df[df.iloc[:, 0] == 'USA'].set_index(df.columns[1]).iloc[:, 1:]
        df = (1000*df.astype(float)).round(0).astype(int) # convert from thousands to individuals
        return df.rename(index=int).set_axis(range(101), axis=1)

    hist = prep(dfs['Estimates'])
    merged = {
        name: hist.combine_first(prep(dfs[sheet])).reindex(range(1950, 2101)).rename_axis('year').T
        for sheet, name in zip(sheets[1:], ['medium', 'high', 'low'])
    }
    return merged
