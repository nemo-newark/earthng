"""The engine ground (options.groundBlock) over tubes and by roads: generator.lua
ROADS.tubeRoofOf, VEG.gridOverTube, VEG.gridUnderRoad (the Mitchell Interchange, Milwaukee)."""
import unittest
from pathlib import Path

from lupa.luajit21 import LuaRuntime

SOURCE = Path(__file__).resolve().parents[1] / 'mod/lua/ge/extensions/e2r/generator.lua'

# a straight tube along x from 0 to 100 at floor 10, half width 5 (hw 4 + side + shell), and the
# Lua the tests share: strips as build() hands them to ROADS.bore (points, hw, edge, tags)
HARNESS = '''
local generator = ...
local function up(name)
  for i = 1, 300 do
    local n, v = debug.getupvalue(generator.build, i)
    if not n then break end
    if n == name then return v end
  end
  error(name .. ' not found')
end
local ROADS, VEG = up('ROADS'), up('VEG')
local function strip(x0, x1, y, z, tags)
  local pts = {}
  for k = 0, 10 do pts[#pts + 1] = {x0 + (x1 - x0) * k / 10, y, z} end
  local s = {points = pts, hw = 4, tags = tags or {highway = 'primary', tunnel = 'yes', layer = '-1'}}
  s.edge = function(k, offset, dz)
    local p = pts[k]
    return {p[1], p[2] + offset, p[3] + (dz or 0)}
  end
  return s
end
return ROADS, VEG, strip
'''


class TubeGroundTests(unittest.TestCase):
    def setUp(self):
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        generator = self.lua.execute(SOURCE.read_text(encoding='utf8'))
        self.ROADS, self.VEG, self.strip = self.lua.execute(HARNESS, generator)
        self.top = 10 + self.ROADS.portal.head + self.ROADS.portal.shell + self.ROADS.BORE.over

    def roof(self, *strips):
        _, within, roof = self.ROADS.bore(self.lua.table_from(list(strips)))
        return within, roof

    def test_a_tubes_roof_reaches_its_side_by_pad_and_knows_its_mouths(self):
        _, roof = self.roof(self.strip(0, 100, 0, 10))
        top, mouth = roof(50, 0, 3)
        self.assertAlmostEqual(top, self.top, places=3)
        self.assertFalse(mouth)
        self.assertIsNotNone(roof(50, 7, 3)[0], 'beside the tube, within pad of its plan')
        self.assertIsNone(roof(50, 9, 3), 'past pad')
        self.assertTrue(roof(2, 0, 3)[1], 'the open end at x = 0 is a mouth')
        self.assertTrue(roof(98, 0, 3)[1])
        self.assertFalse(roof(10, 0, 3)[1], '10 m in is no mouth')

    def test_a_tube_that_goes_on_in_the_next_strip_has_no_mouth_there(self):
        _, roof = self.roof(self.strip(0, 100, 0, 10), self.strip(100, 200, 0, 10))
        self.assertFalse(roof(100, 0, 3)[1])
        self.assertTrue(roof(198, 0, 3)[1])

    def options(self, *strips, segments=()):
        within, roof = self.roof(*strips)
        bins = {}
        for s in segments:
            bins.setdefault(0 * 65536 + 0 + 32768 * 65536 + 32768, []).append(s)
        o = {'tube': within, 'roof': roof, 'raw': self.lua.eval('function() return 12 end'),
             'segmentBins': self.lua.table_from({k: self.lua.table_from(v) for k, v in bins.items()}), 'roadLift': .1}
        return self.lua.table_from(o)

    def test_the_ground_lies_on_the_roof_off_a_mouth_and_opens_at_one(self):
        o = self.options(self.strip(0, 100, 0, 10))
        z, hole, mouth, own = self.VEG.gridOverTube(o, 50, 0)
        self.assertAlmostEqual(z, self.top + self.ROADS.TUBE_COVER.cover, places=3)
        self.assertFalse(hole)
        self.assertTrue(own)
        self.assertFalse(self.VEG.gridOverTube(o, 50, 7)[3], 'beside the tube: not its own plan')
        z, hole, mouth, own = self.VEG.gridOverTube(o, -.5, 0)
        self.assertEqual(hole, 'cut', 'before the portal, the square across it: a hole')
        self.assertTrue(mouth and not own)
        z, hole, mouth, own = self.VEG.gridOverTube(o, 1, 0)
        self.assertFalse(hole, 'in the tube, its square wholly over the roof: drawn')
        self.assertAlmostEqual(z, self.top + self.ROADS.TUBE_COVER.cover, places=3)
        z, hole, mouth, own = self.VEG.gridOverTube(o, 1, 6.5)
        self.assertFalse(hole or mouth or own, 'beside the tube at its mouth: the ground on the roof, its square across the wall drawn')
        self.assertAlmostEqual(z, self.top + self.ROADS.TUBE_COVER.cover, places=3)
        z, hole, mouth, own = self.VEG.gridOverTube(o, -1.5, 0)
        self.assertEqual(hole, 'cut', 'before the portal, its square meeting the tube: a hole at the ground under the road')
        self.assertIsNone(z)
        self.assertFalse(own)
        z, hole, mouth, own = self.VEG.gridOverTube(o, -2.5, 0)
        self.assertTrue(mouth)
        self.assertFalse(hole, 'before the mouth: the ground as it is')
        self.assertIsNone(z)

    def segment(self, x0, x1, y, z, width=8, surface=True, tunnel=False):
        a, b = self.lua.table_from([x0, y, z]), self.lua.table_from([x1, y, z])
        return self.lua.table_from({'a': a, 'b': b, 'dx': x1 - x0, 'dy': 0, 'len2': (x1 - x0) ** 2, 'width': width,
                                    'surface': surface, 'waterTunnel': tunnel, 'road': self.lua.table_from({})})

    def test_the_ground_by_a_road_stays_under_it(self):
        # I-94 east of the Mitchell Interchange: a ramp 1.5 m over it, 9 m to its side
        low, ramp = self.segment(0, 40, 10, 236.9), self.segment(0, 40, 19, 238.4)
        o = self.options(self.strip(500, 600, 500, 0), segments=(low, ramp))
        under = self.VEG.gridUnderRoad
        self.assertAlmostEqual(under(o, 20, 15.5, 237.7), 237.0, places=3, msg='by the low road: under it')
        self.assertAlmostEqual(under(o, 20, 22.5, 239.0), 238.5, places=3)
        self.assertEqual(under(o, 20, 30, 239.0), 239.0, 'past the reach')
        self.assertEqual(under(o, 20, 10, 230.0), 230.0, 'never lifted')
        deck = self.segment(0, 40, 40, 250, surface=False)      # a bridge's deck: the ground stays under it too
        o = self.options(self.strip(500, 600, 500, 0), segments=(deck,))
        self.assertAlmostEqual(under(o, 20, 45, 253.0), 250.1, places=3)

    def test_over_a_roof_only_a_road_over_the_roof_counts(self):
        cut = self.segment(0, 40, 0, 10)                       # the road that leaves the tube
        over = self.segment(20, 21, -20, 15.3)                 # a road over it (along y)
        over['b'][1], over['b'][2] = 20, 20
        over['dx'], over['dy'], over['len2'] = 0, 40, 1600
        o = self.options(self.strip(500, 600, 500, 0), segments=(cut, over))
        self.assertEqual(self.VEG.gridUnderRoad(o, 10, 3, 16.0, 15.6), 16.0, 'the low road does not pull the roof down')
        self.assertAlmostEqual(self.VEG.gridUnderRoad(o, 20, 3, 16.0, 15.6), 15.4, places=3)
        tunnel = self.segment(0, 40, 0, 10, surface=False, tunnel=True)
        o = self.options(self.strip(500, 600, 500, 0), segments=(tunnel,))
        self.assertEqual(self.VEG.gridUnderRoad(o, 10, 3, 12.0), 12.0, 'a tunnel road off a mouth: no')
        self.assertAlmostEqual(self.VEG.gridUnderRoad(o, 10, 3, 12.0, None, True), 10.1, places=3, msg='at a mouth: yes')

    def test_a_road_on_into_a_tube_untagged_pulls_no_ground_beside_it(self):
        # I-43's way before the Mitchell Interchange's tube runs 3.5 m on under its roof
        # (the tests' bins hold x, y 0-50 only: the tube from 40)
        z = self.top + self.ROADS.TUBE_COVER.cover
        into = self.segment(0, 43.5, 10, 10)
        o = self.options(self.strip(40, 140, 10, 10), segments=(into,))
        under = self.VEG.gridUnderRoad
        self.assertEqual(under(o, 42, 17.5, z), z, 'beside the tube, by the road under its roof: the roof stays')
        self.assertAlmostEqual(under(o, 30, 15, 12.0), 10.1, places=3, msg='before the portal: under the road')
        end = self.segment(0, 40, 10, 10)                       # the way ends at the portal
        o = self.options(self.strip(40, 140, 10, 10), segments=(end,))
        self.assertEqual(under(o, 43, 17.5, z), z, 'beside the tube past the road\'s end: the roof stays')

if __name__ == '__main__':
    unittest.main()
