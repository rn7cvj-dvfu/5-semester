from collections import defaultdict, deque


def is_bipartite_and_can_be_colored(n, m, k, edges):
    if k < 2:  
        return -1

    def is_bipartite(graph):
        color = {}
        for node in graph:
            if node not in color:
                queue = deque([node])
                color[node] = 0
                while queue:
                    current = queue.popleft()
                    for neighbor in graph[current]:
                        if neighbor not in color:
                            color[neighbor] = 1 - color[current]
                            queue.append(neighbor)
                        elif color[neighbor] == color[current]:
                            return False, {}
        return True, color

    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)

    is_bipartite_graph, color = is_bipartite(graph)

    if not is_bipartite_graph:
        return -1

    return 1


n, m, k = map(int, input().split())

edges = [tuple(map(int, input().split())) for _ in range(m)]

result = is_bipartite_and_can_be_colored(n, m, k, edges)
print(result)
