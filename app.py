from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st


EXAMPLES = Path(__file__).parent / 'examples'


def read_sample(source):
    table = pd.read_csv(source)
    if 'price_gbp' not in table:
        raise ValueError('В CSV нужен столбец price_gbp.')
    prices = pd.to_numeric(table['price_gbp'], errors='coerce')
    if prices.empty or not np.isfinite(prices).all():
        raise ValueError('В price_gbp должны быть числа без пропусков.')
    table['price_gbp'] = prices
    return table


ROOM_NAMES = {
    'Entire home/apt': 'Жильё целиком',
    'Private room': 'Отдельная комната',
    'Shared room': 'Общая комната',
    'Hotel room': 'Номер в отеле',
}


def show_listings(table):
    required = {'listing_id', 'latitude', 'longitude', 'neighbourhood_cleansed', 'room_type',
                'accommodates', 'minimum_nights'}
    missing = required.difference(table.columns)
    if missing:
        st.info('Для карты и подбора добавьте в CSV поля: ' + ', '.join(sorted(missing)))
        return

    rows = table.copy()
    for col in ['latitude', 'longitude', 'accommodates', 'minimum_nights']:
        rows[col] = pd.to_numeric(rows[col], errors='coerce')
    rows = rows[
        rows['latitude'].between(-85, 85) & rows['longitude'].between(-180, 180)
        & rows['accommodates'].gt(0) & rows['minimum_nights'].ge(0) & rows['price_gbp'].gt(0)
    ].dropna(subset=['listing_id', 'neighbourhood_cleansed', 'room_type']).copy()
    if rows.empty:
        st.info('В этой выборке нет объявлений с подходящими координатами, условиями и ценой.')
        return
    rows['room_type'] = rows['room_type'].replace(ROOM_NAMES)
    a, b = st.columns(2)
    district = a.selectbox('Район', ['Все районы', *sorted(rows['neighbourhood_cleansed'].astype(str).unique())])
    room = b.selectbox('Тип жилья', ['Все типы', *sorted(rows['room_type'].astype(str).unique())])
    a, b, c = st.columns(3)
    guests = a.number_input('Гостей', min_value=1, value=2)
    nights = b.number_input('Ночей', min_value=1, value=3)
    budget = c.number_input('Бюджет за ночь, £', min_value=1, value=250)
    selected = rows[
        rows['accommodates'].ge(guests) & rows['minimum_nights'].le(nights)
        & rows['price_gbp'].le(budget)
    ].copy()
    if district != 'Все районы':
        selected = selected[selected['neighbourhood_cleansed'] == district]
    if room != 'Все типы':
        selected = selected[selected['room_type'] == room]
    if selected.empty:
        st.info('По этим условиям ничего не найдено. Попробуйте увеличить бюджет или выбрать другой район.')
        return

    selected = selected.sort_values('price_gbp')
    selected['total'] = (selected['price_gbp'] * nights).round(2)
    a, b, c = st.columns(3)
    a.metric('Подходит объявлений', len(selected))
    b.metric('Медиана за ночь', f'£{selected.price_gbp.median():,.0f}')
    c.metric('Поездка от', f'£{selected.total.min():,.2f}')
    st.caption('Оценка по прогнозу модели')

    colors = [[248, 204, 139], [239, 146, 86], [216, 79, 56], [150, 34, 52]]
    bands = np.searchsorted([100, 200, 300], selected['price_gbp'], side='right')
    selected['color'] = [colors[i] for i in bands]
    selected['radius'] = 35 + 22 * bands
    selected['listing_id'] = selected['listing_id'].astype(str)
    layer = pdk.Layer(
        'ScatterplotLayer', selected, get_position='[longitude, latitude]',
        get_fill_color='color', get_radius='radius', radius_min_pixels=3,
        pickable=True, stroked=True, get_line_color=[95, 55, 55], line_width_min_pixels=0.5,
    )
    span = max(selected.latitude.max() - selected.latitude.min(),
               (selected.longitude.max() - selected.longitude.min()) * 0.6, 0.005)
    view = pdk.ViewState(latitude=(selected.latitude.max() + selected.latitude.min()) / 2,
                         longitude=(selected.longitude.max() + selected.longitude.min()) / 2,
                         zoom=float(np.clip(np.log2(100 / span), 7, 14)))
    st.pydeck_chart(pdk.Deck(
        layers=[layer], initial_view_state=view, map_provider='carto', map_style='light',
        tooltip={'text': '{neighbourhood_cleansed} · {room_type}\n£{price_gbp} за ночь · £{total} за поездку'},
    ))
    st.caption('Чем точка на карте крупнее и краснее, тем дороже цена за ночь. Ценовые группы можно выделить следующие: до £100, от £100 до £199, от £200 до £299 и £300 и более.')
    st.dataframe(selected[['listing_id', 'neighbourhood_cleansed', 'room_type', 'accommodates',
                           'minimum_nights', 'price_gbp', 'total']].rename(columns={
        'listing_id': 'Объявление', 'neighbourhood_cleansed': 'Район', 'room_type': 'Тип жилья',
        'accommodates': 'Вместимость', 'minimum_nights': 'Мин. ночей',
        'price_gbp': 'За ночь, £', 'total': 'За поездку, £',
    }), hide_index=True, use_container_width=True)


st.set_page_config(page_title='Прогноз цены ночи', layout='wide')
st.title('Прогноз цены ночи в Лондоне')

samples = []
tables = {}
with st.expander('Данные · замените июньский или сентябрьский CSV'):
    left, right = st.columns(2)
    for column, label, filename in [
        (left, 'Базовая', 'june.csv'),
        (right, 'Новая', 'september.csv'),
    ]:
        with column:
            upload = st.file_uploader(f'{label} выборка', type='csv')
            try:
                table = read_sample(upload if upload is not None else EXAMPLES / filename)
            except (ValueError, UnicodeError) as error:
                st.error(str(error))
                st.stop()
            tables[label] = table
            prices = table['price_gbp']
            samples.append(pd.DataFrame({'Цена, £': prices, 'Выборка': label}))
            st.caption(f'{upload.name if upload is not None else filename} · {len(prices)} объявлений')

    st.caption(
        'Загрузите файл в формате CSV. Для сравнения выборок нужен столбец `price_gbp`. '
        'Для карты и подбора также нужны `listing_id`, `latitude`, `longitude`, '
        '`neighbourhood_cleansed`, `room_type`, `accommodates` и `minimum_nights`.'
    )

search, compare = st.tabs(['Карта и подбор', 'Сравнение выборок'])
with search:
    label = st.radio('Выборка для подбора', list(tables), index=1, horizontal=True)
    show_listings(tables[label])
with compare:
    data = pd.concat(samples, ignore_index=True)
    stats = data.groupby('Выборка', sort=False)['Цена, £'].agg(['count', 'mean', 'median', 'min', 'max'])
    stats.columns = ['Объявлений', 'Средняя, £', 'Медиана, £', 'Минимум, £', 'Максимум, £']
    st.dataframe(stats.round(2), use_container_width=True)

    st.subheader('Распределение прогнозов')
    edges = np.histogram_bin_edges(data['Цена, £'], bins=30)
    bins = []
    for sample in samples:
        counts, _ = np.histogram(sample['Цена, £'], bins=edges)
        bins.append(pd.DataFrame({
            'От': edges[:-1], 'До': edges[1:], 'Доля': counts / len(sample),
            'Выборка': sample['Выборка'].iloc[0],
        }))
    histogram = alt.Chart(pd.concat(bins)).mark_bar(opacity=0.55).encode(
        x=alt.X('От:Q', bin='binned', title='Цена за ночь, £'),
        x2='До:Q',
        y=alt.Y('Доля:Q', stack=None, axis=alt.Axis(format='%')),
        color='Выборка:N',
        tooltip=['Выборка:N', 'От:Q', 'До:Q', alt.Tooltip('Доля:Q', format='.1%')],
    )
    st.altair_chart(histogram, use_container_width=True)

    st.subheader('Медиана и разброс')
    boxplot = alt.Chart(data).mark_boxplot().encode(
        x=alt.X('Цена, £:Q', title='Цена за ночь, £'),
        y='Выборка:N',
        color='Выборка:N',
    )
    st.altair_chart(boxplot, use_container_width=True)
