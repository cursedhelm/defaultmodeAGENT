"""Browser representation of the TUI graph and projection hooks."""
from __future__ import annotations

import asyncio
from dataclasses import asdict

import numpy as np
from bot_config import config_scope
from tui import shared
from tui.viz_graph import resolve_graph


class Visualization:
    def __init__(self, editors, settings):
        self.editors, self.settings = editors, settings
        self.graphs = {}
        self.projections = {}
        self._lock = asyncio.Lock()

    async def build(self, agent, method='lsa', refresh=False, rebuild=False):
        if method not in {'lsa', 'pca', 'umap'}:
            raise ValueError('Unknown projection method')
        self.editors.agent(agent)
        async with self._lock:
            def calculate():
                with config_scope(self.editors.settings(agent)):
                    graph = resolve_graph(agent, force_source_reload=refresh) if refresh or agent not in self.graphs else self.graphs[agent]
                    ids = graph.memory_ids.tolist()
                    cached = None if rebuild else shared.load_viz_cache(agent, method, ids, graph.source_key)
                    if cached is None:
                        coords = shared.reduce_dimensions_sparse(graph.sparse, method)
                        shared.save_viz_cache(agent, method, ids, coords, graph.raw_magnitudes, graph.source_key)
                    else:
                        coords = cached[0]
                    return graph, np.nan_to_num(coords).tolist()
            graph, coords = await asyncio.to_thread(calculate)
            self.graphs[agent] = graph
            self.projections[(agent, method)] = coords
            # Bound warm graph retention independently from disk cache retention.
            while len(self.graphs) > self.editors.settings(agent).viz.projection_cache_entries:
                old = next(iter(self.graphs))
                del self.graphs[old]
                self.projections = {key: value for key, value in self.projections.items() if key[0] != old}
            return await asyncio.to_thread(self.payload, agent, method)

    def payload(self, agent, method, owner=None, context=False):
        graph = self.graphs.get(agent)
        coords = self.projections.get((agent, method))
        if graph is None or coords is None:
            raise ValueError('Load this projection first')
        rows = [row for row in range(len(graph.memory_ids)) if not owner or context or str(graph.owners[row]) == owner]
        total = len(rows)
        budget = self.settings.viz_max_points
        # A deterministic sample bounds transfer/rendering while full graph search/detail remain available.
        if total > budget:
            rows = [rows[int(index)] for index in np.linspace(0, total - 1, budget)]
        themed = graph.themed_mids(owner)
        return {'source': graph.source_label, 'source_key': graph.source_key, 'stale': graph.stale,
                'users': graph.users, 'runtime': graph.runtime_state, 'total': total, 'shown': len(rows),
                'nodes': [{'id': int(graph.memory_ids[row]), 'x': coords[row][0], 'y': coords[row][1],
                    'owner': graph.owners[row], 'strength': float(graph.raw_magnitudes[row]),
                    'themed': int(graph.memory_ids[row]) in themed,
                    'context': bool(owner and str(graph.owners[row]) != owner)} for row in rows]}

    def node(self, agent, mid, owner=None, extended=False, method='lsa'):
        graph = self.graphs.get(agent)
        if graph is None:
            raise ValueError('Load a graph first')
        node = graph.node_payload(mid)
        if not node:
            raise FileNotFoundError('Memory is absent from this graph')
        coords = self.projections.get((agent, method))
        row = graph.row_for_mid(mid)
        position = {'x': coords[row][0], 'y': coords[row][1]} if coords is not None else None
        return {'node': node, 'position': position, 'connections': [
            {'id': other, 'score': score, 'terms': terms, 'node': graph.node_payload(other)}
            for other, score, terms in graph.connections(mid, top_k=16 if extended else 6, user_id=owner)]}

    def search(self, agent, query, owner=None):
        graph = self.graphs.get(agent)
        if graph is None:
            raise ValueError('Load a graph first')
        return [asdict(hit) for hit in graph.search(query, user_id=owner)]
