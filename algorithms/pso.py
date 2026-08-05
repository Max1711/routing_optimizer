# -*- coding: utf-8 -*-
import numpy as np
from typing import List, Tuple, Optional, Callable, Dict
from osgeo import gdal

class SteinerPSO:
    """
    Particle Swarm Optimization для оптимизации позиций Steiner points.
    Работает в непрерывном пространстве, используя быструю интерполяцию растра.
    """
    
    def __init__(self, raster_path: str, topology: List[Tuple[int, int]], 
                 fixed_nodes: List[Tuple[float, float]], steiner_indices: List[int],
                 swarm_size: int = 30, max_iterations: int = 50,
                 c1: float = 2.0, c2: float = 2.0, w: float = 0.8,
                 progress_callback: Optional[Callable] = None):
        """
        :param raster_path: Путь к Cost-растру
        :param topology: Список ребер (индексы узлов)
        :param fixed_nodes: Координаты фиксированных узлов (скважины, ДНС)
        :param steiner_indices: Индексы Steiner points в списке узлов
        :param swarm_size: Размер роя
        :param max_iterations: Количество итераций
        :param c1: Когнитивный коэффициент
        :param c2: Социальный коэффициент
        :param w: Инерция
        :param progress_callback: Callback для обновления прогресса
        """
        self.raster_path = raster_path
        self.topology = topology
        self.fixed_nodes = np.array(fixed_nodes)
        self.steiner_indices = steiner_indices
        self.swarm_size = swarm_size
        self.max_iterations = max_iterations
        self.c1 = c1
        self.c2 = c2
        self.w = w
        self.progress_callback = progress_callback
        
        # Загружаем растр в память для быстрой интерполяции
        self._load_raster()
        
        # Инициализация роя
        self.particles = self._initialize_swarm()
        self.velocities = self._initialize_velocities()
        self.pbest_positions = self.particles.copy()
        self.pbest_costs = np.full(swarm_size, np.inf)
        self.gbest_position = None
        self.gbest_cost = np.inf

    def _load_raster(self):
        """Загружает растр в numpy array для быстрой интерполяции."""
        ds = gdal.Open(self.raster_path)
        self.raster_array = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
        self.geotransform = ds.GetGeoTransform()
        self.nodata = ds.GetRasterBand(1).GetNoDataValue() or 9999.0
        ds = None
        
        # Заменяем nodata на большое значение
        self.raster_array[self.raster_array == self.nodata] = 9999.0

    def _world_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """Конвертирует мировые координаты в пиксельные (float для интерполяции)."""
        px = (x - self.geotransform[0]) / self.geotransform[1]
        py = (y - self.geotransform[3]) / self.geotransform[5]
        return px, py

    def _get_cost_at(self, x: float, y: float) -> float:
        """Получает стоимость в точке через билинейную интерполяцию."""
        px, py = self._world_to_pixel(x, y)
        
        # Проверка границ
        if px < 0 or px >= self.raster_array.shape[1] - 1 or py < 0 or py >= self.raster_array.shape[0] - 1:
            return 9999.0
        
        # Билинейная интерполяция
        x0, y0 = int(px), int(py)
        x1, y1 = x0 + 1, y0 + 1
        
        dx, dy = px - x0, py - y0
        
        val = (self.raster_array[y0, x0] * (1 - dx) * (1 - dy) +
               self.raster_array[y0, x1] * dx * (1 - dy) +
               self.raster_array[y1, x0] * (1 - dx) * dy +
               self.raster_array[y1, x1] * dx * dy)
        
        return float(val)

    def _calculate_edge_cost(self, p1: np.ndarray, p2: np.ndarray, num_samples: int = 20) -> float:
        """
        Рассчитывает стоимость ребра как интеграл по растру.
        Дискретизирует линию на num_samples точек и суммирует стоимости.
        """
        t = np.linspace(0, 1, num_samples)
        x_coords = p1[0] + t * (p2[0] - p1[0])
        y_coords = p1[1] + t * (p2[1] - p1[1])
        
        total_cost = 0.0
        for x, y in zip(x_coords, y_coords):
            total_cost += self._get_cost_at(x, y)
        
        # Умножаем на длину шага дискретизации
        edge_length = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
        step_length = edge_length / num_samples
        
        return total_cost * step_length

    def _initialize_swarm(self) -> np.ndarray:
        """Инициализирует позиции частиц вокруг начальных позиций Steiner points."""
        # Для простоты: каждая частица — это набор координат всех Steiner points
        # Начальные позиции — среднее между концами ребер
        num_steiner = len(self.steiner_indices)
        particles = np.zeros((self.swarm_size, num_steiner * 2))
        
        for i in range(self.swarm_size):
            for j, s_idx in enumerate(self.steiner_indices):
                # Находим ребра, инцидентные этому Steiner point
                connected_edges = [e for e in self.topology if s_idx in e]
                if connected_edges:
                    # Берем первое ребро и ставим Steiner point в середину
                    edge = connected_edges[0]
                    other_idx = edge[0] if edge[1] == s_idx else edge[1]
                    if other_idx < len(self.fixed_nodes):
                        mid_x = (self.fixed_nodes[s_idx][0] + self.fixed_nodes[other_idx][0]) / 2
                        mid_y = (self.fixed_nodes[s_idx][1] + self.fixed_nodes[other_idx][1]) / 2
                    else:
                        mid_x = self.fixed_nodes[s_idx][0]
                        mid_y = self.fixed_nodes[s_idx][1]
                else:
                    mid_x = self.fixed_nodes[s_idx][0]
                    mid_y = self.fixed_nodes[s_idx][1]
                
                # Добавляем небольшой случайный разброс
                particles[i, j*2] = mid_x + np.random.uniform(-50, 50)
                particles[i, j*2+1] = mid_y + np.random.uniform(-50, 50)
        
        return particles

    def _initialize_velocities(self) -> np.ndarray:
        """Инициализирует скорости частиц."""
        return np.random.uniform(-10, 10, (self.swarm_size, len(self.steiner_indices) * 2))

    def _evaluate_particle(self, particle: np.ndarray) -> float:
        """Оценивает fitness частицы (сумма стоимостей всех ребер)."""
        # Строим полный список узлов: fixed_nodes + текущие позиции Steiner points
        all_nodes = self.fixed_nodes.copy()
        for i, s_idx in enumerate(self.steiner_indices):
            all_nodes[s_idx] = np.array([particle[i*2], particle[i*2+1]])
        
        # Суммируем стоимости всех ребер
        total_cost = 0.0
        for u, v in self.topology:
            if u < len(all_nodes) and v < len(all_nodes):
                cost = self._calculate_edge_cost(all_nodes[u], all_nodes[v])
                total_cost += cost
        
        return total_cost

    def run(self) -> Tuple[np.ndarray, float]:
        """
        Запускает PSO.
        :return: (лучшая позиция Steiner points, лучшая стоимость)
        """
        for iteration in range(self.max_iterations):
            if self.progress_callback:
                pct = int((iteration / self.max_iterations) * 100)
                self.progress_callback(pct)
            
            for i in range(self.swarm_size):
                # Оцениваем текущую позицию
                cost = self._evaluate_particle(self.particles[i])
                
                # Обновляем pbest
                if cost < self.pbest_costs[i]:
                    self.pbest_costs[i] = cost
                    self.pbest_positions[i] = self.particles[i].copy()
                
                # Обновляем gbest
                if cost < self.gbest_cost:
                    self.gbest_cost = cost
                    self.gbest_position = self.particles[i].copy()
            
            # Обновляем скорости и позиции
            for i in range(self.swarm_size):
                r1 = np.random.rand(len(self.steiner_indices) * 2)
                r2 = np.random.rand(len(self.steiner_indices) * 2)
                
                cognitive = self.c1 * r1 * (self.pbest_positions[i] - self.particles[i])
                social = self.c2 * r2 * (self.gbest_position - self.particles[i])
                
                self.velocities[i] = self.w * self.velocities[i] + cognitive + social
                self.particles[i] = self.particles[i] + self.velocities[i]
        
        return self.gbest_position, self.gbest_cost