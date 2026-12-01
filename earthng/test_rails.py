"""Railway and tram tracks (PACK_DATA A5): pack lines, the bed and rails, level crossings."""
import copy
import unittest
from pathlib import Path

from lupa.luajit21 import LuaRuntime
from shapely.geometry import LineString
import numpy as np
import build_country as country
import country_format as binary
import fast_profile
import fast_sources
import fast_style as style
import looks
from test_country import Store

ROOT = Path(__file__).resolve().parents[1]
STREET = {'id': 'street', 'nodes': ['a', 'b'], 'width': 8, 'tags': {'highway': 'residential'},
          'points': [[0, 90, 0], [500, 90, 0]]}
BROAD = {'railway': 'rail', 'gauge': '1520'}
RAIL_LIFT = .05


class PackTests(unittest.TestCase):
    def test_tracks_are_lines_and_tunnels_stay(self):
        for value in style.RAILS:
            with self.subTest(railway=value):
                self.assertEqual(style.line_kind({'railway': value}), 'rail')
        # a tunnel stays a track, with its tag: the pack solves it under the ground (fast_profile)
        self.assertEqual(style.line_kind({'railway': 'rail', 'tunnel': 'yes'}), 'rail')
        self.assertEqual(style.rail_tags({'railway': 'rail', 'tunnel': 'yes', 'layer': '-1'})['tunnel'], 'yes')
        for tags in ({'railway': 'subway'}, {'railway': 'abandoned'},
                     {'railway': 'platform'}, {'railway': 'level_crossing'}):
            with self.subTest(tags=tags):
                self.assertIsNone(style.line_kind(tags))
        # the piece of a track under a road bridge is tagged covered=yes: it stays a track
        self.assertEqual(style.line_kind({'railway': 'rail', 'covered': 'yes'}), 'rail')
        self.assertEqual(style.line_kind({'railway': 'tram', 'covered': 'yes'}), 'rail')
        # a track on a bridge reaches the generator: it keeps the part over a road deck
        self.assertEqual(style.line_kind({'railway': 'rail', 'bridge': 'yes'}), 'rail')

    def test_a_track_keeps_only_the_tags_the_generator_reads(self):
        tags = {'railway': 'rail', 'gauge': '1520', 'electrified': 'contact_line', 'voltage': '3000',
                'name': 'Київ — Фастів', 'operator': 'Укрзалізниця', 'usage': 'main', 'bridge': 'yes'}
        self.assertEqual(style.rail_tags(tags), {'railway': 'rail', 'gauge': '1520', 'electrified': 'contact_line',
                                                 'usage': 'main', 'bridge': 'yes'})

    def test_tracks_stay_whatever_the_layers(self):
        self.assertTrue(looks.keep_scenery('rail', {'cover': False, 'barriers': False, 'pois': False}))

    def test_a_station_ground_stays_paved_in_the_pack(self):
        # an older runtime keeps a yard free of trees; this one draws it in ballast (RAIL.cover)
        self.assertEqual(style.ground_kind({'landuse': 'railway'}), 'paved')

    def test_materials(self):
        track = style.MATERIALS['e2rf_track']
        self.assertTrue(track['alphaTest'])
        self.assertTrue(track['Stages'][0]['opacityMap'].endswith('/real/track_o.data.dds'))
        self.assertEqual(style.MATERIALS['e2rf_ballast']['groundType'], 'GRAVEL')
        for kind in ('rail', 'rail_side'):
            self.assertIn('diffuseColor', style.MATERIALS['e2rf_' + kind]['Stages'][0])

    def test_a_long_track_is_cut_to_the_padded_cell_and_survives_the_format(self):
        store = Store()
        line = (-5, 'rail', {'tags': dict(BROAD)}, LineString([(-3000, 500), (4000, 500)]))
        store.scenery = lambda rect: [line]
        cell = country.compile_cell(store, [0, 0, 1000, 1000])
        rails = [f for f in cell['lines'] if f['kind'] == 'rail']
        self.assertEqual(len(rails), 1)
        xs = [p[0] for p in rails[0]['points']]
        self.assertEqual((min(xs), max(xs)), (-100, 1100))
        back = binary.decode_cell(binary.encode_cell(copy.deepcopy(cell), (0, 0)), (0, 0), [0, 0, 1000, 1000])
        self.assertEqual([f['tags'] for f in back['lines'] if f['kind'] == 'rail'], [BROAD])


def _line(x0, y0, x1, y1, n=20):
    return [[x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n] for k in range(n + 1)]


class SolveTests(unittest.TestCase):
    """Tracks solved with the roads (fast_profile.solve, fast_sources.rail_segments)."""

    @staticmethod
    def height(profile, s):
        return float(np.interp(s, profile[0], profile[1]))

    def test_a_track_under_a_road_bridge_passes_under_its_embankment(self):
        # 30.11, I-94 over the Milwaukee line: the DEM holds the freeway's embankment as ground
        bump = lambda q: 100 + 7 * np.clip(1 - np.abs(np.asarray(q)[:, 1]) / 40, 0, 1)
        road = [{'id': 1, 'tags': {'highway': 'motorway'}, 'xy': _line(-400, 0, -30, 0), 'nodes': [1, 2], 'width': 14},
                {'id': 2, 'tags': {'highway': 'motorway', 'bridge': 'yes', 'layer': '1'}, 'xy': _line(-30, 0, 30, 0, 6),
                 'nodes': [2, 3], 'width': 14},
                {'id': 3, 'tags': {'highway': 'motorway'}, 'xy': _line(30, 0, 400, 0), 'nodes': [3, 4], 'width': 14}]
        rail = [{'id': 4, 'tags': {'railway': 'rail'}, 'xy': _line(0, -500, 0, 500, 50), 'nodes': [-10, -11], 'width': 4}]
        alone, _ = fast_profile.solve(road, bump)
        both, _ = fast_profile.solve(road + rail, bump)
        deck = max(both[1][1])
        self.assertAlmostEqual(deck, max(alone[1][1]), delta=.3, msg='the deck is not lifted for the track')
        under = self.height(both[3], 500)
        self.assertGreaterEqual(deck - under, fast_profile.CLEARANCE - .1)
        self.assertLess(under, 103, 'the track keeps low, not up on the bump')

    def test_a_layer_2_deck_asks_one_clearance_of_a_track_under_it(self):
        # 30.11, I-94 (layer 2) at Washington St: the track under it was pushed 12 m down, a 28 % ramp
        flat = lambda q: np.full(len(q), 100.)
        road = [{'id': 1, 'tags': {'highway': 'motorway'}, 'xy': _line(-400, 0, -30, 0), 'nodes': [1, 2], 'width': 14},
                {'id': 2, 'tags': {'highway': 'motorway', 'bridge': 'yes', 'layer': '2'}, 'xy': _line(-30, 0, 30, 0, 6),
                 'nodes': [2, 3], 'width': 14},
                {'id': 3, 'tags': {'highway': 'motorway'}, 'xy': _line(30, 0, 400, 0), 'nodes': [3, 4], 'width': 14}]
        rail = [{'id': 4, 'tags': {'railway': 'rail'}, 'xy': _line(0, -500, 0, 500, 50), 'nodes': [-10, -11], 'width': 4}]
        p, _ = fast_profile.solve(road + rail, flat)
        deck, under = max(p[1][1]), self.height(p[3], 500)
        self.assertGreaterEqual(deck - under, fast_profile.CLEARANCE)
        self.assertLess(deck - under, fast_profile.CLEARANCE + 1, 'one clearance under it, not two')

    def test_a_rail_bridge_over_a_road_lifts_the_track_and_dips_the_road(self):
        flat = lambda q: np.full(len(q), 100.)
        rail = [{'id': 1, 'tags': {'railway': 'rail'}, 'xy': _line(0, -500, 0, -15, 30), 'nodes': [-1, -2], 'width': 4},
                {'id': 2, 'tags': {'railway': 'rail', 'bridge': 'yes', 'layer': '1'}, 'xy': _line(0, -15, 0, 15, 3),
                 'nodes': [-2, -3], 'width': 4},
                {'id': 3, 'tags': {'railway': 'rail'}, 'xy': _line(0, 15, 0, 500, 30), 'nodes': [-3, -4], 'width': 4}]
        road = [{'id': 4, 'tags': {'highway': 'secondary'}, 'xy': _line(-400, 0, 400, 0, 40), 'nodes': [5, 6], 'width': 10}]
        p, _ = fast_profile.solve(rail + road, flat)
        deck, under = max(p[1][1]), self.height(p[3], 400)
        self.assertGreaterEqual(deck - under, fast_profile.CLEARANCE - .1)
        self.assertGreater(deck, 101, 'the track rises')
        self.assertLess(under, 99, 'the road dips')
        # a track's grade stays gentle
        for k in (0, 2):
            s, h = np.asarray(p[k][0]), np.asarray(p[k][1])
            self.assertLess(np.max(np.abs(np.diff(h) / np.maximum(np.diff(s), .5))), fast_profile.RAIL_GRADE + .01)

    def test_a_track_s_tunnel_lies_a_train_s_height_under_the_street(self):
        # 30.11: the UP line's 290 m tunnel under Mayfair Road, Wauwatosa (43.0358, -88.0474)
        flat = lambda q: np.full(len(q), 100.)
        rail = [{'id': 1, 'tags': {'railway': 'rail'}, 'xy': _line(0, -800, 0, -150, 50), 'nodes': [-1, -2], 'width': 4},
                {'id': 2, 'tags': {'railway': 'rail', 'tunnel': 'yes', 'layer': '-1'}, 'xy': _line(0, -150, 0, 150, 10),
                 'nodes': [-2, -3], 'width': 4},
                {'id': 3, 'tags': {'railway': 'rail'}, 'xy': _line(0, 150, 0, 800, 50), 'nodes': [-3, -4], 'width': 4}]
        road = [{'id': 4, 'tags': {'highway': 'primary'}, 'xy': _line(-400, 0, 400, 0, 40), 'nodes': [5, 6], 'width': 12}]
        p, _ = fast_profile.solve(rail + road, flat)
        street, floor = self.height(p[3], 400), self.height(p[1], 150)
        self.assertGreaterEqual(street - floor, fast_profile.RAIL_UNDERPASS - .15)
        self.assertAlmostEqual(street, 100, delta=.3, msg='the street stays where it is')
        # a road's short underpass keeps a road's depth (a long one dives deeper on its own)
        short = [dict(seg, tags={'highway': 'primary', **{k: v for k, v in seg['tags'].items() if k != 'railway'}},
                      nodes=[-n for n in seg['nodes']]) for seg in rail]
        short[0]['xy'], short[1]['xy'], short[2]['xy'] = _line(0, -800, 0, -25, 50), _line(0, -25, 0, 25, 10), _line(0, 25, 0, 800, 50)
        q, _ = fast_profile.solve(short + road, flat)
        self.assertAlmostEqual(self.height(q[3], 400) - self.height(q[1], 25), fast_profile.UNDERPASS, delta=.15)

    def test_a_street_along_over_a_track_s_tunnel_keeps_it_deep(self):
        # 30.11: the UP line's tunnel runs along under Mayfair Road's east side (Wauwatosa,
        # 43.0336, -88.0469); only a crossing street asked a depth of it, and its roof stood
        # through the road
        flat = lambda q: np.full(len(q), 100.)
        rail = [{'id': 1, 'tags': {'railway': 'rail'}, 'xy': _line(0, -800, 0, -150, 50), 'nodes': [-1, -2], 'width': 4},
                {'id': 2, 'tags': {'railway': 'rail', 'tunnel': 'yes', 'layer': '-1'}, 'xy': _line(0, -150, 0, 150, 10),
                 'nodes': [-2, -3], 'width': 4},
                {'id': 3, 'tags': {'railway': 'rail'}, 'xy': _line(0, 150, 0, 800, 50), 'nodes': [-3, -4], 'width': 4}]
        # its carriageway's edge 2 m over the tube's side
        road = [{'id': 4, 'tags': {'highway': 'primary'}, 'xy': _line(-12, -400, -12, 400, 40), 'nodes': [5, 6], 'width': 18}]
        p, _ = fast_profile.solve(rail + road, flat)
        self.assertAlmostEqual(self.height(p[3], 400), 100, delta=.3, msg='the street stays where it is')
        tunnel = np.asarray(p[1][1])
        self.assertGreaterEqual(100 - tunnel.max(), fast_profile.RAIL_UNDERPASS - .15)
        for k in (0, 2):
            s, h = np.asarray(p[k][0]), np.asarray(p[k][1])
            self.assertLess(np.max(np.abs(np.diff(h) / np.maximum(np.diff(s), .5))), fast_profile.RAIL_GRADE + .01)
        # a street farther off than the tube reaches asks nothing of it
        far = [dict(road[0], xy=_line(-30, -400, -30, 400, 40))]
        q, _ = fast_profile.solve(rail + far, flat)
        self.assertLess(100 - max(q[1][1]), fast_profile.RAIL_UNDERPASS - 1)

    def test_a_foot_bridge_over_a_track_clears_a_train(self):
        # 30.11, the scan at 43.0342, -87.9331 (Milwaukee): a foot bridge over the tracks, solved over
        # the roads alone, stood 3.3-4.9 m over the rails
        class Plain:
            local = staticmethod(lambda lon, lat: (np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)))
        track = {'tags': {'railway': 'rail'}, 'xy': [[100, -200], [100, 200]], 'width': 4., 'prof': [[0, 400], [40, 40]]}
        feet = {1: ({'highway': 'footway', 'bridge': 'yes'}, [(1, 40, 0), (2, 160, 0)])}
        flat = lambda xy: np.full(len(xy), 40.)
        (seg,) = fast_sources.foot_segments(feet, {}, Plain, [], flat, emit=lambda _: None, tracks=[track])
        s, h = seg['prof']
        self.assertGreaterEqual(float(np.interp(60, s, h)), 40 + fast_profile.FOOT_RAIL_CLEAR - .05)
        (bare,) = fast_sources.foot_segments(feet, {}, Plain, [], flat, emit=lambda _: None)
        self.assertLess(max(bare['prof'][1]), 41, 'without the track: low over the ground')

    def test_a_level_crossing_is_one_height_with_its_street(self):
        slope = lambda q: 100 + .02 * np.asarray(q)[:, 0] + .03 * np.asarray(q)[:, 1]
        rail = [{'id': 1, 'tags': {'railway': 'rail'}, 'xy': _line(0, -300, 0, 300, 30), 'nodes': [-1, -2], 'width': 4}]
        road = [{'id': 2, 'tags': {'highway': 'residential'}, 'xy': _line(-200, 0, 200, 0), 'nodes': [1, 2], 'width': 8}]
        p, _ = fast_profile.solve(rail + road, slope)
        self.assertAlmostEqual(self.height(p[0], 300), self.height(p[1], 200), delta=.05)

    def test_a_level_crossing_is_tied_as_hard_as_a_track_is_stiff(self):
        # 30.11, North 13th Street (Milwaukee, 43.0341, -87.9282): at COUPLE the street was solved
        # 0.6 m above its two tracks (a local solve of the index: 0.14 m and 0 m with this weight)
        rail = np.array([True, False, False, False])
        road = np.array([False, True, False, True])     # 2: a tram, neither
        across, along = np.array([[0., 1.]]), np.array([[1., .1]])
        east = np.array([[1., 0.]])
        w = lambda a, b, da: fast_profile.crossing_weights(rail, road, np.array([a]), np.array([b]), da, east)[0]
        self.assertEqual(w(0, 1, across), fast_profile.RAIL_STIFF, 'a track across a street')
        self.assertEqual(w(1, 0, across), fast_profile.RAIL_STIFF, 'the street to the track')
        self.assertEqual(w(0, 1, along), 1., 'a track along a street')
        self.assertEqual(w(2, 1, across), 1., 'a tram across a street: it runs in its streets')
        self.assertEqual(w(1, 3, across), 1., 'two roads')

    def test_a_tram_bends_and_climbs_as_its_streets(self):
        segs = [{'tags': {'railway': 'rail'}}, {'tags': {'railway': 'tram'}}, {'tags': {'highway': 'residential'}}]
        track = fast_profile.track_mask(segs)
        bend, top = fast_profile.edge_rules(segs, track, np.array([0, 1, 2, 1]), np.array([0., 0., 0., .12]))
        self.assertEqual(bend.tolist(), [fast_profile.RAIL_STIFF, 1., 1., 1.])
        self.assertEqual(top[0], fast_profile.RAIL_GRADE)
        self.assertEqual(top[1], fast_profile.TRAM_GRADE)
        self.assertAlmostEqual(top[3], .13, msg='its hill where the DEM is steeper')

    def test_a_streetcar_is_neither_over_nor_under_its_street(self):
        # 30.11, Saint Paul Avenue's bridge and the Hop's: mapped as pieces ending apart, each one's
        # bridge end stood as a deck over the other's approach and both dived 7 m (43.0348, -87.9105)
        segs = [{'tags': {'railway': 'tram', 'bridge': 'yes'}}, {'tags': {'highway': 'tertiary'}},
                {'tags': {'railway': 'rail'}}, {'tags': {'highway': 'motorway', 'bridge': 'yes'}}]
        along, across = np.array([[1., .05]]), np.array([[0., 1.]])
        east = np.array([[1., 0.]])
        f = lambda a, b, d: bool(fast_profile.streetcar_in_street(segs, np.array([a]), np.array([b]), d, east)[0])
        self.assertTrue(f(0, 1, along), 'the tram bridge and its street')
        self.assertTrue(f(1, 0, along), 'the street bridge and its tram')
        self.assertFalse(f(3, 0, across), 'a motorway over the tram')
        self.assertFalse(f(0, 1, across), 'a tram bridge across a street')
        self.assertFalse(f(2, 1, along), 'a railway beside a street')

    def test_ramps_split_within_reach_are_kin(self):
        # 1.12, Howard Avenue over the Lake Parkway (42.9740, -87.8813): a ramp split from another
        # and 8 m on became a bridge, which stood as a deck over its sibling 4 m away
        segs = [{'nodes': [1, 2], 'xy': [[0, 11], [0, 3]]},          # 8 m from the split to the bridge
                {'nodes': [2, 3], 'xy': [[0, 3], [0, -18]]},         # the bridge
                {'nodes': [1, 4], 'xy': [[0, 11], [-4, 3]]},         # the sibling ramp
                {'nodes': [5, 6], 'xy': [[0, 300], [0, 200]]},       # a long road
                {'nodes': [6, 7], 'xy': [[0, 200], [50, 200]]},
                {'nodes': [5, 8], 'xy': [[0, 300], [-50, 300]]}]
        kin = fast_profile.near_kin(segs, lambda a, b: bool(set(segs[a]['nodes']) & set(segs[b]['nodes'])))
        self.assertTrue(kin(1, 2), 'the bridge and its sibling, 8 m from their split')
        self.assertTrue(kin(0, 1))
        self.assertFalse(kin(4, 5), 'two roads 100 m apart along the road between them')
        # counted from the overlap: the sibling's line 8 m from the split is kin, 300 m on it is not
        segs[2]['xy'] = [[0, 11], [-4, 3], [-4, -300]]
        self.assertTrue(kin(1, 2, [-4, 3]))
        self.assertFalse(kin(1, 2, [-4, -290]), 'a ramp crossing far from the split is under the deck')

    def test_a_road_joining_a_bridge_beside_a_deck_is_its_approach(self):
        # 1.12, the Stadium Interchange (43.0325, -87.9739): an off-ramp's approach began 7 m from
        # the freeway's bridge, at the ramp's own bridge beside it
        segs = [{'nodes': [1, 2], 'xy': [[0, 0], [15, 4]]},           # the freeway's bridge
                {'nodes': [3, 4], 'xy': [[-1, -6], [14, -3]]},        # the ramp's bridge beside it
                {'nodes': [4, 5], 'xy': [[14, -3], [300, -240]]},     # the ramp's approach
                {'nodes': [6, 7], 'xy': [[7, 40], [7, 80]]}]          # a road far off, onto a bridge
        segs.append({'nodes': [7, 8], 'xy': [[7, 80], [7, 90]]})
        levels = np.array([1, 1, 0, 0, 1])
        sib = fast_profile.sibling_approach(segs, levels, np.full(5, 9.1 + fast_profile.SIDE_REACH))
        self.assertTrue(sib(0, 2), 'the ramp beside the deck')
        self.assertFalse(sib(0, 3), 'its bridge is 76 m from the deck')

    def test_station_headings_follow_each_segment(self):
        pos = np.array([[0., 0.], [10., 0.], [20., 0.], [5., 5.], [5., 15.]])
        same = np.array([True, True, False, True])
        self.assertEqual(fast_profile.station_headings(pos, same).tolist(), [[10, 0], [10, 0], [10, 0], [0, 10], [0, 10]])

    def test_tracks_split_at_switches_and_keep_apart_from_road_nodes(self):
        class Frame:
            @staticmethod
            def local(lon, lat):
                return [v * 1000 for v in lon], [v * 1000 for v in lat]
        rails = {7: ({'railway': 'rail'}, [(1, 0, 0), (2, .1, 0), (3, .2, 0)]),
                 8: ({'railway': 'rail', 'bridge': 'yes'}, [(2, .1, 0), (4, .1, .1)])}
        segments = fast_sources.rail_segments(rails, Frame, 10)
        self.assertEqual([s['nodes'] for s in segments], [[-2, -3], [-3, -4], [-3, -5]])
        self.assertEqual([s['id'] for s in segments], [10, 11, 12])
        lines = fast_sources.rail_lines(segments[:2], [([0, 100], [1, 2]), ([0, 100], [2, 4])])
        self.assertEqual(lines['7'][0], [0, 0, 1])
        self.assertEqual(lines['7'][-1], [200, 0, 4])
        self.assertEqual(len(lines['7']), 3, 'the shared node once')

    def test_a_clipped_piece_takes_the_solved_line(self):
        line = [[0, 0, 10], [100, 0, 12], [200, 0, 11]]
        out = country._solved_rail(line, LineString([(50, 0), (150, 0)]))
        self.assertEqual([p[:2] for p in out], [[50, 0], [100, 0], [150, 0]])
        self.assertEqual([round(p[2], 3) for p in out], [11, 12, 11.5])
        self.assertIsNone(country._solved_rail(line, LineString([(50, 5), (150, 5)])), 'off the line')

    def test_a_cell_marks_a_solved_track(self):
        store = Store()
        line = (-5, 'rail', {'tags': dict(BROAD)}, LineString([(-3000, 500), (4000, 500)]))
        store.scenery = lambda rect: [line]
        store.rail_line = lambda wid: [[-3000, 500, 50], [4000, 500, 120]] if wid == 5 else None
        cell = country.compile_cell(store, [0, 0, 1000, 1000])
        rail = [f for f in cell['lines'] if f['kind'] == 'rail'][0]
        self.assertEqual(rail['tags'][country.SOLVED_RAIL], '1')
        self.assertAlmostEqual(rail['points'][0][2], 50 + 70 * 2900 / 7000, places=3)


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.g = self.lua.execute((ROOT / 'mod/lua/ge/extensions/e2r/generator.lua').read_text(encoding='utf8'))

    def table(self, value):
        if isinstance(value, dict):
            return self.lua.table_from({k: self.table(v) for k, v in value.items()})
        if isinstance(value, list):
            return self.lua.table_from([self.table(v) for v in value])
        return value

    def build(self, i=0, **cell):
        cell.setdefault('roads', [STREET])
        # tune.lanes 0: the carriageway as one quad a chord in 'e2rf_road' (test_road_lanes has the lanes)
        return self.g.build(self.table([cell]), i, 0, self.table({"terrainStep": 100, "maxTrees": 0, "tune": {"lanes": 0}}))[:2]

    @staticmethod
    def track(points, tags=None, ident='t'):
        return {'id': ident, 'kind': 'rail', 'points': [[x, y, 0] for x, y in points], 'tags': tags or dict(BROAD)}

    def corners(self, layers, material):
        out = []
        for layer in layers:
            for item in layer['items'].values():
                for mesh in (item.meshes or self.lua.table()).values():
                    if mesh.material == material:
                        for k in range(1, len(mesh.faces) + 1):
                            p = mesh.verts[mesh.faces[k].v + 1]
                            out.append((p.x + item.pos[1], p.y + item.pos[2], p.z + item.pos[3]))
        return out

    def test_open_track_is_a_bed_and_two_rails_a_gauge_apart(self):
        layers = self.build(lines=[self.track([[50, 300], [450, 300]])])
        bed, rails, sides = (self.corners(layers, 'e2rf_' + k) for k in ('track', 'rail', 'rail_side'))
        self.assertTrue(bed and rails and sides)
        # the bed: 1.52 m gauge + 1.25 m each side, a few cm over the ground
        self.assertAlmostEqual(min(p[1] for p in bed), 300 - 2.01, places=3)
        self.assertAlmostEqual(max(p[1] for p in bed), 300 + 2.01, places=3)
        heads = sorted({round(p[1], 3) for p in rails})
        self.assertEqual(heads, [299.168, 299.24, 300.76, 300.832])     # inner faces 1.52 m apart
        bed_z = max(p[2] for p in bed)
        self.assertAlmostEqual(max(p[2] for p in rails) - bed_z, .15, delta=.02)
        self.assertAlmostEqual(min(p[2] for p in sides), min(p[2] for p in bed), delta=.02)

    def test_a_standard_gauge_track_outside_the_former_union(self):
        layers = self.build(lines=[self.track([[50, 300], [450, 300]], {'railway': 'rail'})])
        heads = sorted({round(p[1], 3) for p in self.corners(layers, 'e2rf_rail')})
        self.assertAlmostEqual(heads[2] - heads[1], 1.435, places=2)

    def test_a_level_crossing_lays_the_rails_flush_with_the_carriageway(self):
        layers = self.build(lines=[self.track([[200, 20], [200, 160]])])
        road = max(p[2] for p in self.corners(layers, 'e2rf_road') if abs(p[1] - 90) < 4.01)
        on = [p for p in self.corners(layers, 'e2rf_rail') if abs(p[1] - 90) < 3.8]
        self.assertTrue(on)
        for p in on:
            self.assertAlmostEqual(p[2], road + .012, places=3)
        # no bed and no rail sides on the asphalt; the bed comes back past the curb
        self.assertFalse([p for p in self.corners(layers, 'e2rf_track') if abs(p[1] - 90) < 3.9])
        self.assertFalse([p for p in self.corners(layers, 'e2rf_rail_side') if abs(p[1] - 90) < 3.85])
        bed = self.corners(layers, 'e2rf_track')
        self.assertTrue([p for p in bed if 90 + 4 < p[1] < 90 + 6])
        self.assertTrue([p for p in bed if 90 - 6 < p[1] < 90 - 4])

    def test_a_crossing_is_cut_finely_and_open_track_coarsely(self):
        layers = self.build(lines=[self.track([[200, 20], [200, 300]])])
        knots = sorted({round(p[1], 3) for p in self.corners(layers, 'e2rf_rail') if abs(p[0] - 200.832) < 1e-3})
        near = [y for y in knots if abs(y - 90) < 8]
        far = [y for y in knots if y > 200]
        self.assertLessEqual(max(b - a for a, b in zip(near, near[1:])), 1.0 + 1e-6)
        self.assertGreater(min(b - a for a, b in zip(far, far[1:])), 4)

    def test_a_tram_in_the_street_is_only_its_rail_heads(self):
        layers = self.build(lines=[self.track([[100, 90.6], [400, 90.6]], {'railway': 'tram', 'gauge': '1524'})])
        self.assertTrue(self.corners(layers, 'e2rf_rail'))
        self.assertFalse(self.corners(layers, 'e2rf_track'))
        self.assertFalse(self.corners(layers, 'e2rf_rail_side'))

    def test_a_bridge_over_no_deck_draws_nothing(self):
        layers = self.build(lines=[self.track([[50, 300], [450, 300]], {'railway': 'rail', 'bridge': 'yes'})])
        self.assertFalse(self.corners(layers, 'e2rf_rail'))
        self.assertFalse(self.corners(layers, 'e2rf_track'))

    def test_a_kilometre_of_open_track_stays_cheap(self):
        layers = self.build(lines=[self.track([[0, 300], [500, 300]])])
        tris = sum(len(self.corners(layers, 'e2rf_' + k)) // 3 for k in ('track', 'rail', 'rail_side'))
        # 8 m knots: a bed quad and two rails of three quads, 14 triangles: ~1.75 k a kilometre
        self.assertLess(tris * 2, 1900)

    def test_a_siding_has_rail_sides_only_near_a_road(self):
        far = self.build(lines=[self.track([[50, 300], [450, 300]], {**BROAD, 'service': 'siding'})])
        self.assertTrue(self.corners(far, 'e2rf_rail'))
        self.assertFalse(self.corners(far, 'e2rf_rail_side'))
        near = self.build(lines=[self.track([[50, 110], [450, 110]], {**BROAD, 'service': 'siding'})])
        self.assertTrue(self.corners(near, 'e2rf_rail_side'))

    def test_two_tiles_meet_on_the_same_edge(self):
        line = self.track([[300, 300], [555, 340], [700, 345]])
        left = self.build(0, lines=[line])
        right = self.build(1, lines=[line])

        def edge(layers, material):
            return sorted((round(p[1], 3), round(p[2], 3)) for p in self.corners(layers, material) if abs(p[0] - 500) < 1e-6)
        for material in ('e2rf_track', 'e2rf_rail'):
            with self.subTest(material=material):
                self.assertTrue(edge(left, material))
                self.assertEqual(set(edge(left, material)), set(edge(right, material)))

    def test_side_by_side_beds_never_share_a_height(self):
        layers = self.build(lines=[self.track([[50, 300], [450, 300]], ident=f't{n}') for n in range(2)])
        heights = {round(p[2], 4) for p in self.corners(layers, 'e2rf_track')}
        self.assertGreater(len(heights), 1)

    def test_a_station_ground_is_ballast(self):
        ring = [[100, 200], [400, 200], [400, 450], [100, 450], [100, 200]]
        yard = {'id': 'y', 'kind': 'paved', 'tags': {'landuse': 'railway'}, 'rings': [ring]}
        layers = self.build(areas=[yard])
        self.assertTrue(self.corners(layers, 'e2rf_ballast'))
        self.assertFalse(self.corners(layers, 'e2rf_paved'))
        parking = {'id': 'p', 'kind': 'paved', 'tags': {'amenity': 'parking'}, 'rings': [ring]}
        layers = self.build(areas=[parking])
        self.assertTrue(self.corners(layers, 'e2rf_paved'))
        self.assertFalse(self.corners(layers, 'e2rf_ballast'))

    def test_no_tree_or_plant_grows_on_the_bed(self):
        # 30.11, Milwaukee: crowns stood on the tracks and lawn squares holed the bed
        forest = {'id': 'wood', 'kind': 'forest', 'rings': [[[0, 0], [500, 0], [500, 500], [0, 500]]]}
        track = self.track([[0, 300], [500, 300]], {'railway': 'rail'})
        scene = self.g.build(self.table([{'areas': [forest], 'lines': [track]}]), 0, 0,
                             self.table({'terrainStep': 100, 'relief': False, 'tune': {'lanes': 0}}))[1]
        statics = [item for item in scene['items'].values() if item.kind == 'static']
        self.assertTrue(statics, 'the forest is planted')
        bed = 1.435 / 2 + 1.25
        trees = [item for item in statics if 'groundcover' not in item.shape and 'grass' not in item.shape
                 and 'rock' not in item.shape and 'lawn' not in item.name]
        self.assertTrue(trees)
        self.assertFalse([item.shape for item in trees if abs(item.pos[2] - 300) < bed + 2.5])
        self.assertFalse([item.shape for item in statics if abs(item.pos[2] - 300) < bed])
        # the same forest without the track has crowns there
        bare = self.g.build(self.table([{'areas': [forest]}]), 0, 0,
                            self.table({'terrainStep': 100, 'relief': False, 'tune': {'lanes': 0}}))[1]
        self.assertTrue([item for item in bare['items'].values() if item.kind == 'static' and abs(item.pos[2] - 300) < bed])

    def solved(self, points, ident='t', **tags):
        line = self.track([], {'railway': 'rail', 'e2r_solved': '1', **tags}, ident)
        line['points'] = points
        return line

    def test_a_solved_track_shapes_the_ground_into_a_cutting(self):
        terrain = {'rect': [0, 0, 500, 500], 'nx': 21, 'ny': 21, 'heights': [100] * 441}
        line = self.solved([[0, 300, 94], [500, 300, 94]])
        layers = self.g.build(self.table([{'lines': [line], 'terrain': terrain}]), 0, 0,
                              self.table({'terrainStep': 25, 'maxTrees': 0, 'relief': False, 'tune': {'lanes': 0}}))[:2]
        bed = self.corners(layers, 'e2rf_track')
        self.assertTrue(bed)
        self.assertLess(max(p[2] for p in bed), 95, 'the bed lies in the cutting')
        # an unsolved track is laid on the ground as it is
        plain = self.track([[0, 300], [500, 300]], {'railway': 'rail'})
        plain['points'] = [[0, 300, 94], [500, 300, 94]]
        layers = self.g.build(self.table([{'lines': [plain], 'terrain': terrain}]), 0, 0,
                              self.table({'terrainStep': 25, 'maxTrees': 0, 'relief': False, 'tune': {'lanes': 0}}))[:2]
        self.assertGreater(min(p[2] for p in self.corners(layers, 'e2rf_track')), 99)

    def test_a_solved_rail_bridge_has_its_own_deck_over_the_street(self):
        # 30.11, W Layton Ave: a bridge of the track over a street drew nothing
        bridge = self.solved([[200, 60, 7], [200, 120, 7]], bridge='yes', layer='1')
        layers = self.build(lines=[bridge])
        rails = [p for p in self.corners(layers, 'e2rf_rail') if 80 < p[1] < 100]
        self.assertTrue(rails, 'the rails cross the street on the deck')
        self.assertTrue(all(abs(p[2] - (7 + .05 + .15)) < .05 for p in rails))
        concrete = self.corners(layers, 'e2rf_fence_wall')
        self.assertTrue(concrete)
        self.assertAlmostEqual(min(p[2] for p in concrete if 85 < p[1] < 95), 7 - 1.2, places=2)
        # no pier on the street (y 86..94), an abutment at each end
        self.assertFalse([p for p in concrete if 86 < p[1] < 94 and p[2] < 5])
        self.assertTrue([p for p in concrete if p[1] < 61 and p[2] < 1])
        self.assertTrue([p for p in concrete if p[1] > 119 and p[2] < 1])
        # the same bridge of an older pack (heights off the DEM) still draws nothing
        self.assertFalse(self.corners(self.build(lines=[self.track([[200, 60], [200, 120]], {'railway': 'rail', 'bridge': 'yes'})]),
                                      'e2rf_fence_wall'))

    def test_a_double_track_bridge_is_one_deck_with_no_wall_between_or_across_the_tracks(self):
        # 30.11, W Layton Ave: each track's deck put a wall on the other track, and the caps where
        # the bridge's ways meet their approaches' stood across the rails
        lines = [self.solved([[x, 60, 7], [x, 120, 7]], f'b{x}', bridge='yes', layer='1') for x in (198, 202)]
        lines += [self.solved([[x, 120, 7], [x, 200, 7], [x, 260, 0]], f'a{x}') for x in (198, 202)]
        layers = self.build(lines=lines)
        walls = self.corners(layers, 'e2rf_fence_wall')
        bed = 7 + RAIL_LIFT
        # nothing over the two beds (x 196.03..203.97)
        over = [p for p in walls if 196 < p[0] < 204 and p[2] > bed + .1]
        self.assertFalse(over)
        # the outer walls stand
        self.assertTrue([p for p in walls if p[0] < 196 and p[2] > bed + .5])
        self.assertTrue([p for p in walls if p[0] > 204 and p[2] > bed + .5])

    def test_a_raised_track_over_a_lower_track_stays_an_open_deck(self):
        # 30.11, Washington St: a 20 m bridge way, its approaches' walls began at the lower tracks
        lower = self.solved([[0, 200, 0], [500, 200, 0]], 'low')
        upper = self.solved([[200, 120, 7], [200, 280, 7]], 'up')
        walls = self.corners(self.build(lines=[lower, upper]), 'e2rf_fence_wall')
        self.assertTrue(walls)
        self.assertFalse([p for p in walls if abs(p[1] - 200) < 3 and p[2] < 5], 'headroom over the lower track: no wall on it')

    def test_a_solved_track_over_low_ground_runs_on_a_walled_embankment(self):
        # 30.11, W Layton Ave: past the bridge's ends the bed fell 5.5 m to the street's ground
        bridge = self.solved([[200, 60, 7], [200, 120, 7]], bridge='yes', layer='1')
        approach = self.solved([[200, 120, 7], [200, 200, 7], [200, 260, 0]], 'a')
        layers = self.build(lines=[bridge, approach])
        rails = [p for p in self.corners(layers, 'e2rf_rail') if 120 < p[1] < 190]
        self.assertTrue(rails)
        self.assertTrue(all(p[2] > 6.5 for p in rails), 'the track keeps its line past the bridge')
        walls = [p for p in self.corners(layers, 'e2rf_fence_wall') if 125 < p[1] < 190]
        self.assertLess(min(p[2] for p in walls), 7 - 1.2 - 1, 'walls down to the ground, under a soffit')
        # where the line meets the ground the track is laid on it again
        self.assertTrue([p for p in self.corners(layers, 'e2rf_track') if p[1] > 252])

    def test_a_rail_bridge_under_a_road_bridge_keeps_its_own_deck(self):
        # 30.11, North-South Freeway over the 20 m rail bridge over two tracks: the freeway's deck
        # 9 m over the rail bridge took its rails, and no rail bridge was drawn
        freeway = {'id': 'fw', 'nodes': ['c', 'd'], 'width': 14, 'tags': {'highway': 'motorway', 'bridge': 'yes', 'layer': '2'},
                   'points': [[0, 200, 16], [500, 200, 16]]}
        bridge = self.solved([[200, 180, 7], [200, 220, 7]], bridge='yes', layer='1')
        layers = self.build(roads=[STREET, freeway], lines=[bridge])
        rails = [p for p in self.corners(layers, 'e2rf_rail') if 185 < p[1] < 215]
        self.assertTrue(rails)
        self.assertTrue(all(abs(p[2] - (7 + RAIL_LIFT + .15)) < .05 for p in rails), 'the rails on the rail bridge, not the freeway')
        self.assertTrue([p for p in self.corners(layers, 'e2rf_ballast') if 185 < p[1] < 215 and abs(p[2] - 7) < .1])

    def test_a_solved_track_lies_at_its_line_the_ground_pressed_under_it(self):
        # 30.11: a track under a short rail bridge lay on the ground the lattice spread from the
        # raised approach beside it, 1-2 m over its line in humps
        terrain = {'rect': [0, 0, 500, 500], 'nx': 21, 'ny': 21, 'heights': [100] * 441}
        low = self.solved([[0, 300, 98], [500, 300, 98]], 'low')
        high = self.solved([[200, 312, 104], [200, 420, 104]], 'high')
        layers = self.g.build(self.table([{'lines': [low, high], 'terrain': terrain}]), 0, 0,
                              self.table({'terrainStep': 25, 'maxTrees': 0, 'relief': False, 'tune': {'lanes': 0}}))[:2]
        rails = [p for p in self.corners(layers, 'e2rf_rail') if abs(p[1] - 300) < 2]
        self.assertTrue(rails)
        self.assertLess(max(p[2] for p in rails), 98 + RAIL_LIFT + .15 + .03, 'the track keeps its line')
        ground = [p for p in self.corners(layers, 'e2rf_ground') if abs(p[1] - 300) < 3]
        self.assertTrue(ground)

    def flat(self, lines, roads=()):
        terrain = {'rect': [0, 0, 500, 500], 'nx': 21, 'ny': 21, 'heights': [100] * 441}
        return self.g.build(self.table([{'lines': lines, 'roads': list(roads), 'terrain': terrain}]), 0, 0,
                            self.table({'terrainStep': 25, 'maxTrees': 0, 'relief': False, 'tune': {'lanes': 0}}))[:2]

    def test_the_gap_between_two_parallel_beds_is_filled(self):
        # 30.11: a tyre caught in the gap between the beds of a double track
        lines = [self.solved([[0, y, 99], [500, y, 99]], f't{y}') for y in (300, 305)]
        ballast = self.corners(self.flat(lines), 'e2rf_ballast')
        middle = [p for p in ballast if 302.4 < p[1] < 302.6]
        self.assertTrue(middle, 'the two fills meet in the middle')
        self.assertTrue(all(abs(p[2] - (99 + RAIL_LIFT)) < .03 for p in middle))
        # the outer edges taper down; nothing between the tracks does
        outer = [p for p in ballast if p[1] < 298 or p[1] > 307]
        self.assertTrue(outer)
        self.assertLess(min(p[2] for p in outer), 99)

    def test_a_bed_tapers_and_keeps_within_a_bridge_deck_at_its_end(self):
        hw = 1.435 / 2 + 1.25
        bridge = self.solved([[200, 60, 99], [200, 120, 99]], bridge='yes', layer='1')
        approach = self.solved([[200, 120, 99], [200, 400, 99]], 'a')
        ballast = self.corners(self.flat([bridge, approach]), 'e2rf_ballast')
        open_ = [abs(p[0] - 200) for p in ballast if 200 < p[1] < 300]
        self.assertGreater(max(open_), hw + 1.4, 'a taper 1.5 m past the bed on open ground')
        self.assertLess(max(open_), hw + 1.5 + .01)
        end = [abs(p[0] - 200) for p in ballast if 119 < p[1] < 121]
        self.assertTrue(end)
        self.assertLessEqual(max(end), hw + .45 + .01, 'no wider than the deck where it meets it')

    def test_a_road_s_verge_stops_at_a_track_s_bed(self):
        # 30.11: a yard's service road 1.1 m over the C&M line, 5 m off it, laid its 4.5 m verge
        # across the first rail (Milwaukee, 43.0341, -87.9416)
        rail, verge = self.g.RAIL, self.g.VERGE
        hw = 1.435 / 2 + 1.25 + 1.5
        line = self.solved([[0, 308, 100], [500, 308, 100]])
        room = rail.vergeRoom(self.table([line]), self.table([0, 0, 500, 500]))
        self.assertLessEqual(303 + room(250, 303, 0, 1, 4.5), 308 - hw, 'stops before the tapered edge')
        self.assertGreater(303 + room(250, 303, 0, 1, 4.5), 308 - hw - .3)
        self.assertEqual(room(250, 303, 0, -1, 4.5), 4.5, 'the side away from the track is as it was')
        self.assertEqual(room(250, 305, 0, 1, 4.5), rail.verge, 'a road on the taper: the least verge')
        self.assertEqual(room(250, 307, 0, 1, 4.5), 4.5, 'a road across the track keeps its verge')
        # ROADS.VERGE.at takes it: the bank ends at the bed, on the ground
        strip = self.lua.eval('function(room) return {edge = function(k, off, top) return {250, 300 + off, top} end} end')(None)
        ground = self.lua.eval('function() return 100 end')
        normal = self.lua.eval('function() return 0, 0, 1 end')
        far = verge.at(strip, 1, 1, 3, 101.1, ground, normal)
        self.assertAlmostEqual(far.w, 4.5)
        near = verge.at(strip, 2, 1, 3, 101.1, ground, normal, room)
        self.assertLessEqual(near.o[2], 308 - hw)
        self.assertEqual(near.o[3], 100)

    def tris(self, layers, prefixes):
        out = []
        for layer in layers:
            for item in layer['items'].values():
                for mesh in (item.meshes or self.lua.table()).values():
                    if str(mesh.material).startswith(prefixes):
                        corners = [mesh.verts[mesh.faces[k].v + 1] for k in range(1, len(mesh.faces) + 1)]
                        corners = [(c.x + item.pos[1], c.y + item.pos[2], c.z + item.pos[3]) for c in corners]
                        out += [tuple(corners[k:k + 3]) for k in range(0, len(corners) - 2, 3)]
        return out

    @staticmethod
    def crossings(tris, orig, dest):
        from test_arches import hit
        return sum(1 for tri in tris if hit(orig, dest, tri))

    def test_two_tracks_in_a_tunnel_share_one_tube_under_the_ground(self):
        # 30.11: the UP line under Mayfair Road, Wauwatosa (43.0358, -88.0474), stopped at both mouths
        lines = [self.solved([[x, 100, 92], [x, 400, 92]], f't{x}', tunnel='yes', layer='-1') for x in (248, 252.5)]
        layers = self.flat(lines)
        rails = self.corners(layers, 'e2rf_rail')
        self.assertTrue([p for p in rails if 150 < p[1] < 350], 'the rails run on in the tunnel')
        wall = self.tris(layers, ('e2rf_fence_wall',))
        ground = self.tris(layers, ('e2rf_col_ground',))
        for x in (248, 250.25, 252.5):
            for z in (93.5, 96.5):
                self.assertEqual(self.crossings(wall, (x, 150, z), (x, 350, z)), 0, (x, z))
            # nothing of the ground in the tube over the rails, its roof RAIL.PASSAGE.clear over them
            self.assertEqual(self.crossings(ground, (x, 250, 92.5), (x, 250, 98.3)), 0, x)
            roof = [min(c[2] for c in tri) for tri in wall if self.crossings([tri], (x, 250, 92.5), (x, 250, 99.5))]
            self.assertTrue(roof, x)
            self.assertAlmostEqual(min(roof), 92 + 6.5, delta=.1)
        # across both tracks: the tube's two walls (inside and outside face each), none between them
        self.assertEqual(self.crossings(wall, (235, 250, 94), (265, 250, 94)), 4)
        # a tunnel the pack has not solved stays off the map
        bare = self.track([(250, 100), (250, 400)], {'railway': 'rail', 'tunnel': 'yes'})
        self.assertFalse(self.corners(self.flat([bare]), 'e2rf_rail'))

    def test_a_road_over_a_track_s_tunnel_puts_no_guard_rail_into_its_tube(self):
        # 30.11: Mayfair Road over the UP line's tunnel (Wauwatosa, 43.0339, -88.0469): the road's
        # embankment rail (ROADS.embankmentRails) stood over the tube, its posts down across the
        # tracks; the tube lies under the rail and the probe 8 m out looks past its far side
        n = 51
        h = lambda x: 20 + 10 * min(1., max(0., (x - 150) / 50.))         # a cutting, then a hill
        terrain = {'rect': [0, 0, 500, 500], 'nx': n, 'ny': n, 'heights': [h(i * 10.) for j in range(n) for i in range(n)]}
        road = {'id': 'r', 'nodes': ['a', 'b'], 'width': 6, 'points': [[0, 250, 24], [500, 250, 24]],
                'tags': {'highway': 'trunk_link', 'oneway': 'yes', 'sidewalk': 'no'}}
        tunnel = self.solved([[100, 255, 17], [500, 255, 17]], 'tt', tunnel='yes', layer='-1')
        layers = self.g.build(self.table([{'lines': [tunnel], 'roads': [road], 'terrain': terrain}]), 0, 0,
                              self.table({'terrainStep': 25, 'maxTrees': 0, 'relief': False, 'tune': {'lanes': 0}}))[:2]
        metal = self.tris(layers, ('e2rf_clad_metal',))
        side = lambda lo, hi: [c for t in metal for c in t if lo < c[1] - 250 < hi and 110 < c[0] < 140]
        self.assertFalse(side(2, 5), 'none over the tube')
        self.assertTrue(side(-5, -2), 'the other side, over the cutting, keeps its rail')

    def test_a_fence_across_a_track_is_left_out_on_its_bed(self):
        # 30.11, the scan at 42.9184, -87.8631 (Milwaukee): a fence mapped across the tracks stood
        # 1.5 m high on the rails; one along the line, the lineside's, stays
        line = self.solved([[0, 300, 100], [500, 300, 100]])
        run = lambda pts: self.lua.table_from([self.lua.table_from([self.lua.table_from(p) for p in pts])])
        across = self.g.RAIL.offTracks(run([[250, 280, 0], [250, 320, 0]]), self.table([line]))
        kept = [[(p[1], p[2]) for p in r.values()] for r in across.values()]
        self.assertEqual(len(kept), 2, 'cut in two at the bed')
        self.assertLessEqual(kept[0][-1][1], 300 - 1.4)
        self.assertGreaterEqual(kept[1][0][1], 300 + 1.4)
        along = self.g.RAIL.offTracks(run([[100, 301, 0], [400, 301, 0]]), self.table([line]))
        self.assertEqual(len(along), 1, 'along the line: as it was')

    def test_a_solved_track_takes_no_road_surface_well_under_its_line(self):
        # 30.11, by the I-94 interchange (Milwaukee, 43.0334, -87.9674): a road 1.4 m under a solved
        # track's line was taken for its level crossing, and 8 m of the rails lay under the ground
        own = 205.4
        self.assertIsNone(self.g.RAIL.ownSurface(own - 1.4, own))
        self.assertEqual(self.g.RAIL.ownSurface(own - .1, own), own - .1, 'a level crossing: its street')
        self.assertIsNone(self.g.RAIL.ownSurface(own + 9, own), 'a deck over it')

    def test_an_approach_rail_stops_off_another_roads_lanes(self):
        # 1.12, the Stadium Interchange (43.0325, -87.9739): an approach's rail ran into the lanes
        # of the freeway beside it
        own = self.table({'points': [[0, 0, 10], [40, 0, 10]], 'hw': 4})
        other = self.table({'points': [[20, -1, 10], [40, -1, 10]], 'hw': 7})
        below = self.table({'points': [[0, 6, 2], [40, 6, 2]], 'hw': 7})
        path = self.table([[x, 4.5, 10] for x in range(0, 41, 5)])
        runs = self.g.railOffRoads(path, self.table([own, other, below]), own)
        runs = [[p[1] for p in run.values()] for run in runs.values()]
        self.assertEqual(runs, [[0, 5, 10, 15]], 'off where the freeway lies at its height; the road 8 m under is no matter')

    def test_a_tram_takes_its_street_well_off_its_line(self):
        # the Hop streetcar's line was solved up to 4 m off its streets (Milwaukee, 43.0345, -87.9115)
        own = 180.
        self.assertEqual(self.g.RAIL.ownSurface(own + 2, own, True), own + 2)
        self.assertIsNone(self.g.RAIL.ownSurface(own + 2, own, False), 'a railway: not its street')
        self.assertIsNone(self.g.RAIL.ownSurface(own + 6, own, True), 'a deck over the tram')
        self.assertTrue(self.g.RAIL.isTram({'tags': {'railway': 'tram'}}))
        self.assertFalse(self.g.RAIL.isTram({'tags': {'railway': 'rail'}}))

    def test_a_car_drives_on_the_bed_and_through_the_rails(self):
        # 30.11: on a solved track's line, over the ground pressed under it, the car met the ground
        collision = self.lua.execute((ROOT / 'mod/lua/ge/extensions/e2r/collision.lua').read_text(encoding='utf8'))
        for kind in ('rail', 'rail_side'):
            self.assertTrue(collision.QUIET.scene['e2rf_' + kind])
        for kind in ('track', 'ballast'):
            self.assertFalse(collision.QUIET.scene['e2rf_' + kind])
            mesh = self.lua.table_from({'material': 'e2rf_' + kind})
            self.assertFalse(collision.quiet(self.lua.table_from([mesh]), 'scene'))


if __name__ == '__main__':
    unittest.main()
