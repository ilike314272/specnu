"""Line list formats: fixed columns and round trips. All records here are made up."""
import unittest

from specnu import linelists as L
from specnu.session import InputError


class Integers(unittest.TestCase):
    def test_letter_extension(self):
        for value, width, text in ((5, 2, " 5"), (-9, 2, "-9"), (100, 2, "A0"), (115, 2, "B5"),
                                   (359, 2, "Z9"), (-10, 2, "a0"), (-23, 2, "b3"),
                                   (1000, 3, "A00"), (1234, 3, "C34")):
            self.assertEqual(L._encode_int(value, width), text)
            self.assertEqual(L._decode_int(text), value)
        self.assertIsNone(L._decode_int("  "))
        with self.assertRaises(InputError):
            L._encode_int(360, 2)
        with self.assertRaises(InputError):
            L._decode_int("x?")

    def test_fortran_fixed(self):
        self.assertEqual(L._fixed(0.075, 5, 4), ".0750")
        self.assertEqual(L._fixed(-0.001234, 8, 6), "-.001234")
        self.assertEqual(L._fixed(12.5, 7, 1), "   12.5")


class Lin(unittest.TestCase):
    RECORDS = [{"upper": [3, 1, 2], "lower": [2, 1, 1], "frequency": 30567.2521,
                "uncertainty": 0.002, "weight": 1.0},
               {"upper": [3, 0, 3], "lower": [2, 0, 2], "frequency": 30601.125,
                "uncertainty": 0.05, "weight": 0.75},
               {"upper": [3, 2, 1], "lower": [2, 2, 0], "frequency": 30601.125,
                "uncertainty": 0.05, "weight": 0.25},
               {"upper": [12, 11, 1], "lower": [101, 10, 2], "frequency": 123456.0,
                "uncertainty": 0.1, "weight": 1.0}]

    def test_round_trip(self):
        text = L.write_lin(self.RECORDS)
        self.assertEqual(text.splitlines()[0][:18], "  3  1  2  2  1  1")
        back = L.read_lin(text)
        for a, b in zip(self.RECORDS, back):
            self.assertEqual({k: b[k] for k in a}, a)
        self.assertEqual(L.read_lin(text, n_qn=3), back)

    def test_assignments_and_blends(self):
        a = L.lin_to_assignments(L.read_lin(L.write_lin(self.RECORDS)))
        self.assertEqual([x.get("blend") for x in a], [None, "lin-blend1", "lin-blend1", None])
        self.assertEqual([x.get("blend_weight") for x in a[1:3]], [0.75, 0.25])
        self.assertEqual(a[0]["uncertainty"], 0.002)
        self.assertEqual((a[0]["upper"], a[0]["lower"], a[0]["observed"]),
                         ([3, 1, 2], [2, 1, 1], 30567.2521))

    def test_errors(self):
        with self.assertRaises(InputError):
            L.read_lin("  1  0  2 100.0\n")                  # odd number of quantum numbers
        with self.assertRaises(InputError):
            L.write_lin([{"upper": [1], "lower": [0, 1], "frequency": 1.0}])


class Catalogue(unittest.TestCase):
    RECORDS = [{"frequency": 115271.2018, "uncertainty": 0.0005, "log_intensity": -5.0105,
                "dof": 2, "elower": 0.0, "gup": 3, "tag": -28001, "qnfmt": 101,
                "upper": [1], "lower": [0]},
               {"frequency": 987654.3210, "uncertainty": 12.3456, "log_intensity": -3.1234,
                "dof": 3, "elower": 1234.5678, "gup": 1001, "tag": 99001, "qnfmt": 303,
                "upper": [110, 3, -12], "lower": [109, 2, 107]}]

    def test_columns(self):
        line = L.write_cat(self.RECORDS[:1]).splitlines()[0]
        self.assertEqual(line[:13], "  115271.2018")
        self.assertEqual(line[13:21], "  0.0005")
        self.assertEqual(line[21:29], " -5.0105")
        self.assertEqual(line[44:51], " -28001")
        self.assertEqual(line[51:55], " 101")
        self.assertEqual(line[55:57], " 1")
        self.assertEqual(line[67:69], " 0")

    def test_round_trip(self):
        back = L.read_cat(L.write_cat(self.RECORDS))
        for a, b in zip(self.RECORDS, back):
            self.assertEqual({k: b[k] for k in a}, a)

    def test_intensity_unit(self):
        self.assertAlmostEqual(L.cat_log_intensity(1e-20), -20 + 18.476820702927927, 12)


class Hitran(unittest.TestCase):
    RECORDS = [{"molecule": 5, "isotopologue": 1, "wavenumber": 2143.271100,
                "intensity": 4.4e-19, "einstein_a": 14.7, "gamma_air": 0.0512, "gamma_self": 0.058,
                "elower": 3.8450, "n_air": 0.75, "delta_air": -0.002143,
                "global_upper": "1", "global_lower": "0", "local_upper": "", "local_lower": "R  1",
                "error_codes": "466552", "references": "123456789012", "flag": " ",
                "g_upper": 5.0, "g_lower": 3.0},
               {"molecule": 12, "isotopologue": 11, "wavenumber": 0.123456, "intensity": 1.0e-30,
                "einstein_a": 0.0, "gamma_air": 0.1, "gamma_self": 0.2, "elower": 12345.6789,
                "n_air": 0.5, "delta_air": 0.0, "global_upper": "v2=1", "global_lower": "v2=0",
                "local_upper": "  3  1  2", "local_lower": "  2  1  1", "error_codes": "",
                "references": "", "flag": "*", "g_upper": 105.0, "g_lower": 75.0}]

    def test_record_width_and_round_trip(self):
        text = L.write_hitran(self.RECORDS)
        lines = text.splitlines()
        self.assertEqual([len(x) for x in lines], [160, 160])
        self.assertEqual(lines[0][:15], " 51 2143.271100")
        self.assertEqual(lines[1][2], "A")
        back = L.read_hitran(text)
        for a, b in zip(self.RECORDS, back):
            for k, v in a.items():
                if isinstance(v, float):
                    self.assertAlmostEqual(b[k], v, 12, k)
                elif isinstance(v, str):
                    self.assertEqual(b[k].strip(), v.strip(), k)
                else:
                    self.assertEqual(b[k], v, k)

    def test_short_record(self):
        with self.assertRaises(InputError):
            L.read_hitran(" 51   2143.271100\n")


class ExoMol(unittest.TestCase):
    def test_round_trip(self):
        states = [{"id": 1, "energy": 0.0, "g": 1, "J": 0, "uncertainty": 0.0, "labels": ["e", "0"]},
                  {"id": 2, "energy": 3.845033, "g": 3, "J": 1, "uncertainty": 1e-6,
                   "labels": ["e", "0"]},
                  {"id": 3, "energy": 100.5, "g": 4, "J": 1.5, "uncertainty": 0.01, "labels": []}]
        trans = [{"upper": 2, "lower": 1, "einstein_a": 7.203e-8, "wavenumber": 3.845033},
                 {"upper": 3, "lower": 2, "einstein_a": 1.5e-3}]
        s = L.read_exomol_states(L.write_exomol_states(states))
        self.assertEqual(s, states)
        self.assertEqual(L.read_exomol_trans(L.write_exomol_trans(trans)), trans)


class Csv(unittest.TestCase):
    def test_round_trip_and_mapping(self):
        rows = [{"frequency": 1.5, "upper": [1, 0, 1], "lower": [0, 0, 0], "note": "R(0)",
                 "uncertainty": None}]
        text = L.write_csv(rows)
        self.assertEqual(L.read_csv(text), rows)
        mapped = L.read_csv("Freq (MHz),Err\n100.25,0.01\n\n", {"Freq (MHz)": "frequency",
                                                                 "Err": "uncertainty"})
        self.assertEqual(mapped, [{"frequency": 100.25, "uncertainty": 0.01}])
        self.assertEqual(L.read_csv(""), [])


if __name__ == "__main__":
    unittest.main()
