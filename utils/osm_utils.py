# -*- coding: utf-8 -*-
from typing import Dict, List

# Словарь весов по умолчанию. 
# 1.0 = базовая стоимость, 10 = высокое препятствие, 9999 = абсолютно непроходимая зона
DEFAULT_OSM_WEIGHTS = {
    # Дороги (чем выше класс, тем дороже пересечение)
    "highway:motorway": 10.0,
    "highway:trunk": 8.0,
    "highway:primary": 5.0,
    "highway:secondary": 3.0,
    "highway:residential": 2.0,
    
    # Землепользование
    "landuse:forest": 4.0,
    "landuse:industrial": 6.0,
    "landuse:residential": 7.0,
    
    # Природные объекты
    "natural:water": 999.0,
    "natural:wood": 4.0,
    "natural:wetland": 8.0,  # Болота — сложные для прокладки
    
    # Водные объекты
    "waterway:river": 999.0,
    "waterway:stream": 50.0,
    
    # === НОВЫЕ НЕПРОХОДИМЫЕ ЗОНЫ (максимальный вес) ===
    "boundary:protected_area": 9999.0,  # ООПТ, заповедники
    "leisure:nature_reserve": 9999.0,   # Природные заказники
    "building:yes": 9999.0,             # Любые здания и строения
    
    "default": 1.0  # Стоимость по умолчанию для незасеченных территорий
}

def get_default_weights_table() -> List[Dict[str, any]]:
    """Возвращает список словарей для инициализации таблицы весов в UI."""
    return [{"tag": tag, "weight": weight} for tag, weight in DEFAULT_OSM_WEIGHTS.items() if tag != "default"]

def parse_osm_tag(key: str, value: str) -> str:
    """Формирует строковый ключ для сопоставления, например 'highway:motorway'."""
    return f"{key}:{value}".lower()