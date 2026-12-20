# Spambase

[UCI, набор 94](https://archive.ics.uci.edu/dataset/94/spambase). 4 601 письмо, 57 числовых признаков и метка Class. Метка 1 обозначает спам, метка 0 обозначает обычную почту.

Из корня проекта выполните `python src/download_data.py --variant V8`. При первом запуске скрипт обращается к UCI через ucimlrepo. Если сервис недоступен, скрипт запрашивает CSV напрямую у UCI. Повторный запуск использует сохранённый файл. Для ручной загрузки сохраните [исходный CSV](https://archive.ics.uci.edu/static/public/94/data.csv) как `data/spambase.csv`.

M. Hopkins, E. Reeber, G. Forman, J. Suermondt (1999). Spambase. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C53G6X). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). При обработке Class переименован в spam, строки разделены на обучающую и тестовую части.
