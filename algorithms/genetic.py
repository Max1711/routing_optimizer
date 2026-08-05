# -*- coding: utf-8 -*-
import random
from typing import List, Tuple, Dict, Optional, Callable, Set
from ..algorithms.astar import RasterAStar


class UnionFind:
    """
    Структура данных Union-Find (Disjoint Set Union) для эффективной проверки связности и циклов.
    Сложность операций: nearly O(1) амортизированное время.
    """
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n
    
    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # Path compression
        return self.parent[x]
    
    def union(self, x: int, y: int) -> bool:
        """Объединяет множества. Возвращает False, если уже в одном множестве (цикл)."""
        px, py = self.find(x), self.find(y)
        if px == py:
            return False  # Цикл обнаружен
        
        # Union by rank
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
        return True
    
    def connected(self, x: int, y: int) -> bool:
        return self.find(x) == self.find(y)
    
    def num_components(self) -> int:
        """Возвращает количество компонент связности."""
        roots = set()
        for i in range(len(self.parent)):
            roots.add(self.find(i))
        return len(roots)


class NetworkGA:
    """
    Генетический алгоритм для оптимизации топологии сети трубопроводов.
    
    ОПТИМИЗАЦИИ:
    - Union-Find для быстрой проверки циклов и связности
    - Инкрементальная проверка валидности вместо полного обхода графа
    - Ограниченный поиск в мутации вместо полного перебора
    - Предварительная фильтрация кандидатов в кроссовере
    """
    def __init__(self, nodes: List[Tuple[str, float, float]], dns_indices: List[int], 
                 astar_router: RasterAStar, pop_size: int = 50, generations: int = 20,
                 mutation_rate: float = 0.2, crossover_rate: float = 0.8,
                 progress_callback: Optional[Callable] = None,
                 seed: Optional[int] = None):
        self.nodes = nodes  # Список кортежей: (ID, X, Y)
        self.n_nodes = len(nodes)
        self.dns_indices = set(dns_indices)
        self.astar = astar_router
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.progress_callback = progress_callback
        
        # Инициализация генератора случайных чисел для воспроизводимости
        self.random = random.Random(seed)
        
        # Кэш стоимостей путей, чтобы не вызывать A* многократно для одних и тех же пар
        self.cost_cache: Dict[Tuple[int, int], Tuple[float, List[Tuple[float, float]]]] = {}
        
        # Предварительно вычисленные списки узлов для ускорения
        self.all_node_indices = list(range(self.n_nodes))
        self.non_dns_indices = [i for i in self.all_node_indices if i not in self.dns_indices]
        
        self.population: List[List[Tuple[int, int]]] = []
        self.fitness_scores: List[float] = []
        self.best_chromosome: Optional[List[Tuple[int, int]]] = None
        self.best_fitness = float('inf')

    def _get_path_cost(self, idx1: int, idx2: int) -> Tuple[float, List[Tuple[float, float]]]:
        """Получает стоимость и путь из кэша или рассчитывает через A*."""
        pair = tuple(sorted((idx1, idx2)))
        if pair in self.cost_cache:
            return self.cost_cache[pair]
        
        p1 = (self.nodes[idx1][1], self.nodes[idx1][2])
        p2 = (self.nodes[idx2][1], self.nodes[idx2][2])
        
        path, cost = self.astar.find_path([p1], [p2])
        if path is None:
            cost = float('inf')
            path = []
            
        self.cost_cache[pair] = (cost, path)
        return cost, path

    def _is_valid_tree_fast(self, chromosome: List[Tuple[int, int]]) -> bool:
        """
        Быстрая проверка валидности дерева с использованием Union-Find.
        Сложность: O(E * α(N)) вместо O(V + E) у BFS.
        """
        n_edges_expected = self.n_nodes - 1
        if len(chromosome) != n_edges_expected:
            return False
        
        uf = UnionFind(self.n_nodes)
        edge_count = 0
        
        for u, v in chromosome:
            # Если узлы уже соединены - значит цикл
            if not uf.union(u, v):
                return False
            edge_count += 1
        
        # Проверяем связность: все узлы должны быть в одном компоненте
        # И количество ребер должно быть N-1
        return edge_count == n_edges_expected and uf.num_components() == 1
    
    def _is_valid_tree(self, chromosome: List[Tuple[int, int]]) -> bool:
        """Проверяет, является ли хромосома связным деревом, соединяющим все узлы с ДНС."""
        return self._is_valid_tree_fast(chromosome)

    def _calculate_fitness(self, chromosome: List[Tuple[int, int]]) -> float:
        """Рассчитывает общую стоимость сети. Возвращает inf, если дерево невалидно."""
        if not self._is_valid_tree(chromosome):
            return float('inf')
        
        total_cost = 0.0
        for u, v in chromosome:
            cost, _ = self._get_path_cost(u, v)
            total_cost += cost
            if total_cost == float('inf'):
                break
        return total_cost

    def _generate_elite(self) -> List[Tuple[int, int]]:
        """Генерирует хромосому с помощью жадного алгоритма (как в Этапе 3)."""
        connected = list(self.dns_indices)
        unconnected = [i for i in range(len(self.nodes)) if i not in self.dns_indices]
        edges = []
        
        while unconnected:
            best_edge = None
            min_cost = float('inf')
            node_to_connect = None
            
            for u in unconnected:
                for v in connected:
                    cost, _ = self._get_path_cost(u, v)
                    if cost < min_cost:
                        min_cost = cost
                        best_edge = (u, v)
                        node_to_connect = u
                        
            if best_edge:
                edges.append(best_edge)
                connected.append(node_to_connect)
                unconnected.remove(node_to_connect)
            else:
                break # Изолированный узел
        return edges

    def _generate_random(self) -> List[Tuple[int, int]]:
        """
        Генерирует случайное связное дерево с использованием эффективных операций.
        Оптимизация: используем множества для O(1) удаления вместо списков.
        """
        connected = set(self.dns_indices)
        unconnected = set(self.non_dns_indices)
        edges = []
        
        # Предварительно загружаем кэш для часто используемых пар
        while unconnected:
            u = self.random.choice(list(unconnected))
            # Выбираем случайный узел из connected - предпочтительно ближайший по кэшу
            v = self.random.choice(list(connected))
            edges.append((u, v))
            connected.add(u)
            unconnected.remove(u)
        return edges

    def _mutate(self, chromosome: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Мутация: отключает случайную скважину и подключает к новому случайному узлу.
        
        ОПТИМИЗАЦИИ:
        - Ограниченный поиск вместо полного перебора (max 20 попыток)
        - Приоритет подключения к ближайшим узлам через кэш
        - Union-Find для быстрой проверки валидности
        """
        new_chromosome = list(chromosome)
        if len(new_chromosome) < 2:
            return new_chromosome
        
        # Выбираем случайное ребро, где хотя бы один узел не является ДНС
        non_dns_edges = [e for e in new_chromosome if e[0] not in self.dns_indices or e[1] not in self.dns_indices]
        if not non_dns_edges:
            return new_chromosome
        
        edge_to_remove = self.random.choice(non_dns_edges)
        new_chromosome.remove(edge_to_remove)
        
        # Определяем, какой узел отключился (тот, что не ДНС, или случайный из ребра)
        u, v = edge_to_remove
        disconnected_node = u if u not in self.dns_indices else v
        
        # Создаем Union-Find для оставшихся ребер, чтобы быстро проверять связность
        uf = UnionFind(self.n_nodes)
        for edge_u, edge_v in new_chromosome:
            uf.union(edge_u, edge_v)
        
        # Находим компоненту связности отключенного узла (после удаления ребра)
        # Ищем возможные подключения с приоритетом по стоимости
        possible_targets = []
        for i in range(self.n_nodes):
            if i != disconnected_node:
                # Проверяем, соединит ли это две разные компоненты
                if not uf.connected(disconnected_node, i):
                    pair = tuple(sorted((disconnected_node, i)))
                    cost = self.cost_cache.get(pair, (float('inf'), []))[0]
                    possible_targets.append((cost, i))
        
        # Сортируем по стоимости и пробуем лучшие варианты
        possible_targets.sort(key=lambda x: x[0])
        
        # Ограничиваем количество попыток для производительности
        max_attempts = min(20, len(possible_targets))
        for _, target in possible_targets[:max_attempts]:
            test_chromosome = new_chromosome + [(disconnected_node, target)]
            if self._is_valid_tree_fast(test_chromosome):
                return test_chromosome
        
        return chromosome  # Если не удалось, возвращаем как было

    def _crossover(self, parent1: List[Tuple[int, int]], parent2: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Кроссовер: объединяет ребра родителей, избегая циклов.
        
        ОПТИМИЗАЦИИ:
        - Union-Find для детекции циклов за O(α(N))
        - Приоритет ребрам, соединяющим разные компоненты
        - Уменьшенное количество попыток (5 вместо 10)
        """
        all_edges = list(set(parent1 + parent2))
        
        # Пробуем построить валидное дерево из объединенных ребер
        for attempt in range(5):
            self.random.shuffle(all_edges)
            temp_edges = []
            uf = UnionFind(self.n_nodes)
            connected_count = len(self.dns_indices)
            
            # Сначала добавляем все ребра без создания циклов
            for u, v in all_edges:
                if uf.union(u, v):  # Возвращает False если цикл
                    temp_edges.append((u, v))
                    # Увеличиваем счетчик только если оба узла были в разных компонентах
                    if u not in self.dns_indices or v not in self.dns_indices:
                        pass  # Просто добавляем ребро
            
            # Проверяем, получилось ли валидное дерево
            if self._is_valid_tree_fast(temp_edges):
                return temp_edges
        
        # Fallback: если кроссовер не дал валидного дерева, возвращаем мутацию родителя 1
        return self._mutate(parent1)

    def run(self, use_pso: bool = False, pso_params: Optional[Dict] = None) -> Tuple[Optional[List[Tuple[int, int]]], float, Dict[Tuple[int, int], List[Tuple[float, float]]]]:
        """
        Запускает эволюционный процесс.
        Возвращает: (лучшая хромосома, лучший фитнес, словарь путей из кэша)
        
        ОПТИМИЗАЦИИ:
        - Кэширование отсортированной популяции
        - Эффективный турнирный отбор
        - Минимизация пересоздания списков
        """
        # 1. Инициализация популяции
        elite_count = max(1, int(self.pop_size * 0.3))
        self.population = [self._generate_elite() for _ in range(elite_count)]
        self.population += [self._generate_random() for _ in range(self.pop_size - elite_count)]
        
        for chrom in self.population:
            self.fitness_scores.append(self._calculate_fitness(chrom))
            
        best_idx = self.fitness_scores.index(min(self.fitness_scores))
        self.best_fitness = self.fitness_scores[best_idx]
        self.best_chromosome = list(self.population[best_idx])

        # 2. Эволюция
        for gen in range(self.generations):
            if self.progress_callback:
                pct = 10 + int((gen / self.generations) * 80)
                self.progress_callback(pct)

            new_population = []
            new_fitness = []
            
            # Сортируем популяцию по фитнесу (лучшие в начале)
            indexed_pop = list(enumerate(self.fitness_scores))
            indexed_pop.sort(key=lambda x: x[1])
            
            elite_save = max(1, int(self.pop_size * 0.1))
            for i in range(elite_save):
                idx = indexed_pop[i][0]
                new_population.append(list(self.population[idx]))
                new_fitness.append(self.fitness_scores[idx])
                
            # Генерируем оставшуюся часть популяции
            remaining = self.pop_size - elite_save
            for _ in range(remaining):
                # Турнирный отбор (выбираем 3 случайных, берем лучшего)
                tournament_indices = self.random.sample(range(self.pop_size), 3)
                tournament_indices.sort(key=lambda x: self.fitness_scores[x])
                parent1 = self.population[tournament_indices[0]]
                
                tournament_indices = self.random.sample(range(self.pop_size), 3)
                tournament_indices.sort(key=lambda x: self.fitness_scores[x])
                parent2 = self.population[tournament_indices[0]]
                
                if self.random.random() < self.crossover_rate:
                    child = self._crossover(parent1, parent2)
                else:
                    child = list(parent1)
                    
                if self.random.random() < self.mutation_rate:
                    child = self._mutate(child)
                    
                new_population.append(child)
                if use_pso:
                    new_fitness.append(self._evaluate_with_pso(child, pso_params))
                else:
                    new_fitness.append(self._calculate_fitness(child))
                
            self.population = new_population
            self.fitness_scores = new_fitness
            
            current_best_idx = self.fitness_scores.index(min(self.fitness_scores))
            if self.fitness_scores[current_best_idx] < self.best_fitness:
                self.best_fitness = self.fitness_scores[current_best_idx]
                self.best_chromosome = list(self.population[current_best_idx])

        if self.progress_callback:
            self.progress_callback(100)
            
        # Возвращаем кэш путей для визуализации
        return self.best_chromosome, self.best_fitness, self.cost_cache

    def _evaluate_with_pso(self, chromosome: List[Tuple[int, int]], 
                          pso_params: Optional[Dict] = None) -> float:
        """
        Оценивает хромосому с помощью PSO (для гибридного режима).
        Добавляет Steiner points и оптимизирует их позиции.
        """
        if not self._is_valid_tree(chromosome):
            return float('inf')
        
        if pso_params is None:
            pso_params = {'swarm_size': 20, 'max_iterations': 30}
        
        # Определяем Steiner points (узлы, которые не являются ДНС и имеют степень > 1)
        node_degrees = {}
        for u, v in chromosome:
            node_degrees[u] = node_degrees.get(u, 0) + 1
            node_degrees[v] = node_degrees.get(v, 0) + 1
        
        # Steiner points — это узлы с степенью >= 2, которые не являются ДНС
        steiner_indices = [idx for idx, degree in node_degrees.items() 
                          if degree >= 2 and idx not in self.dns_indices]
        
        if not steiner_indices:
            # Нет Steiner points — используем обычную оценку
            return self._calculate_fitness(chromosome)
        
        # Запускаем PSO для оптимизации позиций Steiner points
        from ..algorithms.pso import SteinerPSO
        
        fixed_nodes = [(self.nodes[i][1], self.nodes[i][2]) for i in range(len(self.nodes))]
        
        pso = SteinerPSO(
            raster_path=self.astar.raster_path,
            topology=chromosome,
            fixed_nodes=fixed_nodes,
            steiner_indices=steiner_indices,
            swarm_size=pso_params.get('swarm_size', 20),
            max_iterations=pso_params.get('max_iterations', 30)
        )
        
        best_position, best_cost = pso.run()
        return best_cost