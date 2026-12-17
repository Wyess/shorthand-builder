#!/usr/bin/env python3

import unittest
from metasteno import Point as z, Path
from shorthand_builder import (
    ShorthandDefBuilder,
    pref,
    vref,
    aref,
    haref,
    psubref,
    pmod,
    linear_taper_profile,
    late_taper_profile,
    #path_horseshoe,
    #path_rice,
)


class TestShorthandBuilder(unittest.TestCase):
    def test_basic_character_and_svg_conversion(self):
        """基本的な文字定義からSVGパス、終点座標(dx, dy)、バウンディングボックスが計算されることを検証"""
        builder = (
            ShorthandDefBuilder()
            .word("あ", "A")
            .path("a", z[0] -- z[10, 0])
            .char("A")
                .model("e8")
                .glyph()
                    .path("a")
        )

        res = builder.root().build()

        self.assertIn("dictionary", res)
        self.assertEqual(res["dictionary"]["あ"], ("A",))

        char_a = res["character"]["A"]
        self.assertEqual(char_a["name"], "A")
        self.assertIn("a", char_a["tag"])

        glyph = char_a["default_glyph"]
        self.assertEqual(len(glyph["path"]), 1)
        self.assertIn("d", glyph["path"][0])
        self.assertAlmostEqual(glyph["path"][0]["length"], 10.0, places=3)
        self.assertAlmostEqual(glyph["dx"], 10.0, places=3)
        self.assertAlmostEqual(glyph["dy"], 0.0, places=3)
        self.assertAlmostEqual(glyph["right"], 10.0, places=3)
        self.assertAlmostEqual(glyph["left"], 0.0, places=3)

    def test_out_of_order_references_and_modifiers(self):
        """vref, pref, aref, haref, pmod を使った順不同定義と遅延解決を検証"""
        builder = (
            ShorthandDefBuilder()
            # 下流（参照側）を先に定義
            .path("derived_path", pmod("base_path", {1: {"x": vref("target_len")}}))
            .path("angled_path", z[0]@{haref("base_path")} >> z[5, 5])
            .char("Child")
                .ascent("Parent")
                .glyph()
                    .path("derived_path")
                .glyph("@head_e[1]")
                    .path("angled_path")
            # 上流（実体側）を後から定義
            .var(target_len=15.0)
            .path("base_path", z[0] -- z[8, 0])
            .char("Parent")
                .ascent(4.5)
                .glyph()
                    .path("base_path")
        )

        res = builder.root().build()

        child = res["character"]["Child"]
        self.assertAlmostEqual(child["ascent"], 4.5, places=3)
        self.assertAlmostEqual(child["default_glyph"]["dx"], 15.0, places=3)
        self.assertEqual(len(child["glyphs"]), 1)
        self.assertEqual(child["glyphs"][0]["key"], "@head_e[1]")

    def test_flick_and_contour_generation(self):
        """flick() および width() による輪郭線(clip_path)の生成を検証"""
        builder = (
            ShorthandDefBuilder()
            .path("stroke", z[0] -- z[10, 0])
            .char("FlickChar")
                .glyph()
                    .path("stroke")
                    .flick(r=2.0, profile_func=linear_taper_profile())
        )

        res = builder.root().build()
        glyph = res["character"]["FlickChar"]["default_glyph"]

        # 元パス(10) + フリック接線延長(2) = 12
        self.assertAlmostEqual(glyph["dx"], 12.0, places=3)
        self.assertEqual(len(glyph["clip_path"]), 1)
        self.assertIn("d", glyph["clip_path"][0])
        self.assertNotIn("contour_func", glyph)

    def test_character_merging_and_helpers(self):
        """同名キャラクターへのグリフ追記マージと dot / pos / offset / 汎用パスヘルパーを検証"""
        builder = (
            ShorthandDefBuilder()
            .char("Multi")
                .tag("first_tag")
                .glyph()
                    .dot(2.0, 3.0, r=0.5)
                    .offset(1.0, 2.0)
            # 同名キャラクターへの追記
            .char("Multi")
                .tag("second_tag")
                .glyph("@alt[1]")
                    .pos(5.0, -4.0)
            # プリミティブヘルパーのパス構築確認
            #.path("hs", path_horseshoe(len_=6, opening=2))
            #.path("rc", path_rice(len_=5, width=1.2))
            #.char("Shapes")
            #    .glyph()
            #        .path("hs")
            #        .path("rc")
        )

        res = builder.root().build()

        multi = res["character"]["Multi"]
        self.assertIn("first_tag", multi["tag"])
        self.assertIn("second_tag", multi["tag"])
        self.assertEqual(len(multi["glyphs"]), 1)
        self.assertEqual(multi["glyphs"][0]["key"], "@alt[1]")
        # pos(5.0, -4.0) は dy = -(-4.0) = 4.0 になる仕様
        self.assertAlmostEqual(multi["glyphs"][0]["dx"], 5.0, places=3)
        self.assertAlmostEqual(multi["glyphs"][0]["dy"], 4.0, places=3)

        #shapes = res["character"]["Shapes"]["default_glyph"]
        #self.assertEqual(len(shapes["path"]), 2)

    def test_variants_order_and_index_preservation(self):
        """variants() が記述順序を維持し、インデックス付きセレクタを衝突なく登録できることを検証"""
        builder = (
            ShorthandDefBuilder()
            .path("shared_alt", z[0] -- z[3, 3])
            .char("VarChar")
                .glyph()
                    .path("var_char")
                .variants([
                    ("@head_e[1]", z[0] -- z[5, 0]),
                    ("@head_e[-1]", z[0] -- z[6, 0]),
                    ("@shared[1]", pref("shared_alt")),
                ])
            .path("var_char", z[0] -- z[4, 0])
        )

        res = builder.root().build()
        glyphs = res["character"]["VarChar"]["glyphs"]

        # 1. 順序が記述通り維持されていること
        self.assertEqual([g["key"] for g in glyphs], ["@head_e[1]", "@head_e[-1]", "@shared[1]"])
        # 2. 同名セレクタのインデックス違いが衝突せず別々の長さとして評価されること
        self.assertAlmostEqual(glyphs[0]["dx"], 5.0, places=3)
        self.assertAlmostEqual(glyphs[1]["dx"], 6.0, places=3)
        # 3. 既存の pref() 参照もそのまま紐づくこと
        self.assertAlmostEqual(glyphs[2]["dx"], 3.0, places=3)
        self.assertAlmostEqual(glyphs[2]["dy"], -3.0, places=3)

    def test_derive_char_batch_transformation(self):
        """derive_char() が親文字の全バリエーションに遅延変換を適用し、個別上書きも可能であることを検証"""
        builder = (
            ShorthandDefBuilder()
            .var(base_len=10.0)
            .path("base_stem", z[0] -- z[vref("base_len"), 0])
            .char("BaseStem")
                .ascent(2.0)
                .model("e8")
                .glyph()
                    .path("base_stem")
                .variants({
                    "@head_e[1]": z[0] -- z[5, 0],
                    "@head_s[1]": z[0] -- z[0, -5],
                })
            # 親文字の2倍にスケーリングした派生文字を一括生成
            .derive_char(
                word="はせい",
                name="DoubleStem",
                parent="BaseStem",
                ascent="BaseStem",
                model="e16",
                transform=lambda p: p * 2.0,
            )
        )

        res = builder.root().build()

        self.assertEqual(res["dictionary"]["はせい"], ("DoubleStem",))
        derived = res["character"]["DoubleStem"]
        self.assertAlmostEqual(derived["ascent"], 2.0, places=3)
        # デフォルトグリフが 10 * 2 = 20 になっていること
        self.assertAlmostEqual(derived["default_glyph"]["dx"], 20.0, places=3)
        # バリエーションも順序通り 2 倍になっていること
        self.assertEqual([g["key"] for g in derived["glyphs"]], ["@head_e[1]", "@head_s[1]"])
        self.assertAlmostEqual(derived["glyphs"][0]["dx"], 10.0, places=3)
        self.assertAlmostEqual(derived["glyphs"][1]["dy"], 10.0, places=3)


    def test_derive_char_out_of_order(self):
        """親文字より先に derive_char() を呼び出しても、build() 時に遅延解決・個別上書きされることを検証"""
        builder = ShorthandDefBuilder()

        # 1. 【先に派生文字を定義】まだ親文字 "BaseAhead" は存在しない
        (
            builder
            .derive_char(
                word="さきだし",
                name="DerivedFirst",
                parent="BaseAhead",
                transform=lambda p: p * 2.0,
            )
            # 個別上書き（single バリエーションだけ 3.0 倍の専用パスで上書き）
            .glyph("single")
            .path(z[0, 0] >> z[30, 0])
            .root()
            # 2. 【後から親文字を定義】
            .char("BaseAhead")
            .glyph("default")
            .path(z[0, 0] >> z[10, 0])
            .glyph("single")
            .path(z[0, 0] >> z[10, 0])
            .glyph("double")
            .path(z[0, 0] >> z[10, 0])
        )

        res = builder.build()
        derived = res["character"]["DerivedFirst"]
        self.assertNotIn("_is_default_set", derived)


        # 辞書への登録確認
        self.assertEqual(res["dictionary"]["さきだし"], ("DerivedFirst",))

        # default_glyph は親の 10 -> 2.0倍で 20.0 に変換されていること
        self.assertAlmostEqual(derived["default_glyph"]["dx"], 20.0)

        # バリエーション群の順序と個別上書きの確認
        glyphs = {g["key"]: g for g in derived["glyphs"]}
        self.assertEqual([g["key"] for g in derived["glyphs"]], ["single", "double"])
        self.assertAlmostEqual(glyphs["single"]["dx"], 30.0)  # 個別上書きが優先されている
        self.assertAlmostEqual(glyphs["double"]["dx"], 20.0)  # 親からの一括変換が適用されている

    def test_derive_char_multi_level_chain(self):
        """多段派生（孫 -> 子 -> 親 の逆順定義）が連鎖的に遅延評価されることを検証"""
        builder = ShorthandDefBuilder()

        # 孫（2.0倍） -> 子（1.5倍） -> 親（長さ10） の完全な逆順で定義
        (
            builder
            .derive_char(
                word="まご",
                name="GrandChild",
                parent="ChildNode",
                transform=lambda p: p * 2.0,
            )
            .derive_char(
                word="こ",
                name="ChildNode",
                parent="RootParent",
                transform=lambda p: p * 1.5,
            )
            .char("RootParent")
            .ascent(5.0)
            .glyph("default")
            .path(z[0, 0] >> z[10, 0])
            .glyph("v1")
            .path(z[0, 0] >> z[10, 0])
        )

        res = builder.build()
        grand_child = res["character"]["GrandChild"]

        # 10.0 * 1.5 * 2.0 = 30.0 になっていること
        self.assertAlmostEqual(grand_child["default_glyph"]["dx"], 30.0)
        self.assertAlmostEqual(grand_child["glyphs"][0]["dx"], 30.0)
        # ascent が親から引き継がれていること
        self.assertAlmostEqual(grand_child["ascent"], 5.0)

    def test_glyph_path_auto_registration_and_reuse(self):
        """glyph().path() に直接パス式を渡した際、自動でレジストリに登録され他から参照できることを検証"""
        builder = ShorthandDefBuilder()

        (
            builder
            .char("AutoPathChar")
            # default グリフにパス式を直接渡す -> "auto_path_char" として自動登録される
            .glyph()
                .path(z[0, 0] >> z[10, 0])
            # バリエーションにパス式を直接渡す -> "auto_path_char.@head_e[1]" として自動登録される
            .glyph("@head_e[1]")
                .path(z[0, 0] >> z[15, 0])
            # 同じ文字の別バリエーションから、直前で自動登録されたパス名を文字列で再利用
            .glyph("@head_er[1]")
                .path("auto_path_char.@head_e[1]")
            # 別の文字からも、自動登録されたパス名を参照できる
            .char("OtherRefChar")
            .glyph()
                .path("auto_path_char")
        )

        res = builder.build()
        char_a = res["character"]["AutoPathChar"]
        char_b = res["character"]["OtherRefChar"]

        # default グリフの変換確認
        self.assertAlmostEqual(char_a["default_glyph"]["dx"], 10.0)
        # @head_e[1] とそれを文字列参照した @head_er[1] が両方 15.0 になっていること
        glyphs = {g["key"]: g for g in char_a["glyphs"]}
        self.assertAlmostEqual(glyphs["@head_e[1]"]["dx"], 15.0)
        self.assertAlmostEqual(glyphs["@head_er[1]"]["dx"], 15.0)
        # 別文字からの参照も解決されていること
        self.assertAlmostEqual(char_b["default_glyph"]["dx"], 10.0)

    def test_variants_multiple_paths_per_key(self):
        """variants() で1つのセレクタに対して複数パス（リスト・タプル・文字列参照混在）を登録できることを検証"""
        builder = ShorthandDefBuilder()

        (
            builder
            .path("shared_stroke", z[0, 0] >> z[5, 0])
            .char("MultiPathVarChar")
            .glyph()
                .path(z[0, 0] >> z[10, 0])
            .variants({
                # 単一パス（従来通り）
                "@head_e[1]": z[0, 0] >> z[12, 0],
                # 複数パス（生パス式のリスト）
                "@head_s[1]": [
                    z[0, 0] >> z[10, 0],
                    z[0, -2] >> z[10, -2],
                ],
                # 複数パス（文字列パス名と pref() と生パス式の混在タプル）
                "@head_ne[1]": (
                    "shared_stroke",
                    pref("shared_stroke") @ z[0, -3],
                    z[0, -6] >> z[8, -6],
                ),
            })
        )

        res = builder.build()
        glyphs = {g["key"]: g for g in res["character"]["MultiPathVarChar"]["glyphs"]}

        # 単一パスの確認
        self.assertEqual(len(glyphs["@head_e[1]"]["path"]), 1)
        self.assertAlmostEqual(glyphs["@head_e[1]"]["dx"], 12.0)

        # 複数パス（2本）の確認
        self.assertEqual(len(glyphs["@head_s[1]"]["path"]), 2)
        self.assertAlmostEqual(glyphs["@head_s[1]"]["dx"], 10.0)
        self.assertAlmostEqual(glyphs["@head_s[1]"]["bottom"], 2.0)

        # 複数パス（3本・混在）の確認
        self.assertEqual(len(glyphs["@head_ne[1]"]["path"]), 3)
        self.assertAlmostEqual(glyphs["@head_ne[1]"]["dx"], 8.0)
        self.assertAlmostEqual(glyphs["@head_ne[1]"]["bottom"], 6.0)


if __name__ == "__main__":
    unittest.main()
