#!/usr/bin/env python3

from __future__ import annotations
from dataclasses import dataclass, field, is_dataclass, fields
from collections import defaultdict
from collections.abc import Iterable, Mapping
import math
from math import radians
from cmath import rect
import re
from typing import Callable, Any

import pyx
from pyx.metapost.path import (
    smoothknot,
    tensioncurve,
)

from lazy_dag import LazyNode, LazyList, LazyDict, LazyRegistry,LazyRef, lazy_func
from metasteno import Point as z, Path, Point
from .model2tags import model2tags


# ==========================================
# グローバルレジストリ & 参照ヘルパー関数
# ==========================================

_DEFAULT_REGISTRY = LazyRegistry()


def get_registry() -> LazyRegistry:
    return _DEFAULT_REGISTRY


def reset_registry() -> LazyRegistry:
    global _DEFAULT_REGISTRY
    _DEFAULT_REGISTRY = LazyRegistry()
    return _DEFAULT_REGISTRY


def ref(target: str, reg: LazyRegistry | None = None) -> LazyNode:
    r = reg or _DEFAULT_REGISTRY
    if target.startswith("$"):
        target = "variable." + target[1:]
    elif target.startswith("c."):
        target = "character." + target[2:]
    return r.ref(target)


def vref(target: str, reg: LazyRegistry | None = None) -> LazyNode:
    return (reg or _DEFAULT_REGISTRY).ref(f"variable.{target}")


def pref(target: str, reg: LazyRegistry | None = None) -> LazyNode:
    return (reg or _DEFAULT_REGISTRY).ref(f"path.{target}")


def psubref(target: str, idx=None, start=None, stop=None, reg: LazyRegistry | None = None) -> LazyNode:
    return lazy_func(Path.get_subpath)(pref(target, reg), idx, start, stop)


def cref(target: str, reg: LazyRegistry | None = None) -> LazyNode:
    return (reg or _DEFAULT_REGISTRY).ref(f"character.{target}")


def haref(target: str, reg: LazyRegistry | None = None) -> LazyNode:
    return lazy_func(Path.get_head_angle)(pref(target, reg))


def aref(target: str, reg: LazyRegistry | None = None) -> LazyNode:
    return cref(target, reg)["ascent"]


def pmod(target: str, param: dict, reg: LazyRegistry | None = None) -> LazyNode:
    return lazy_func(Path.modify)(pref(target, reg), param)


# ==========================================
# テーパープロファイル関数
# ==========================================

def constant_profile(c):
    assert 0 <= c <= 1.0
    return lambda t: c


def late_taper_profile(n=6):
    return lambda t: 1.0 - (t ** n)


def abrupt_taper_profile(threshold=0.8):
    return lambda t: 1.0 if t < threshold else 1.0 - (t - threshold) / (1.0 - threshold)


def bow_profile():
    return lambda t: math.sin(t * math.pi)


def linear_taper_profile():
    return lambda t: 1.0 - t


# ==========================================
# データ構造 & 変換ロジック
# ==========================================

def camel_to_snake(text: str) -> str:
    pattern = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
    return pattern.sub('_', text).lower()


def smart_asdict(obj: Any) -> Any:
    if isinstance(obj, (Path, Point, LazyNode)):
        return obj
    if isinstance(obj, (list, tuple, set)):
        return type(obj)(smart_asdict(i) for i in obj)
    if isinstance(obj, dict):
        return {k: smart_asdict(v) for k, v in obj.items()}
    if is_dataclass(obj):
        return {f.name: smart_asdict(getattr(obj, f.name)) for f in fields(obj)}
    return obj


@dataclass(slots=True)
class Glyph:
    key: str
    path: list[Any] = field(default_factory=list)
    clip_path: list[Any] = field(default_factory=list)
    contour_func: Callable | None = None
    tag: set[str] = field(default_factory=set)
    dx: float = 0.0
    dy: float = 0.0
    flick: bool = False
    flick_len: float = 0.0
    ascent: float = 0.0
    top: float = 0.0
    bottom: float = 0.0
    left: float = 0.0
    right: float = 0.0


@dataclass(slots=True)
class Character:
    name: str
    ascent: float = 0.0
    tag: set[str] = field(default_factory=set)
    default_glyph: Glyph | None = None
    glyphs: list[Glyph] = field(default_factory=list)


def _create_bbox(mpaths) -> dict[str, float]:
    bbox = sum(
        [mpath.bbox() for mpath in mpaths],
        start=pyx.bbox.empty()
    )
    u = pyx.unit.length(1)
    return {
        "top": -bbox.top() / u,
        "bottom": -bbox.bottom() / u,
        "left": bbox.left() / u,
        "right": bbox.right() / u,
    }


def _convert_paths_in_glyph(glyph_data: dict) -> dict:
    """解決済みのグリフ辞書内の Path を MetaPost/SVG データに変換する"""
    raw_paths = glyph_data.get('path', [])
    # pos() などで既に {'d': 'M0 0', 'length': 0} になっている場合はスキップ
    if raw_paths and all(isinstance(p, dict) for p in raw_paths):
        del glyph_data["contour_func"]
        if len(glyph_data["tag"]) == 0:
            del glyph_data["tag"]
        return glyph_data

    try:
        mpaths = [
            p.create_metapost_path()
            for p in raw_paths
            if isinstance(p, Path)
        ]
    except Exception as e:
        print(f"Error converting path in glyph '{glyph_data.get('key')}': {e}")
        return glyph_data

    if not mpaths:
        if "contour_func" in glyph_data:
            del glyph_data["contour_func"]
        if "tag" in glyph_data and len(glyph_data["tag"]) == 0:
            del glyph_data["tag"]
        return glyph_data

    if glyph_data["flick"]:
        r = glyph_data["flick_len"]
        tan = mpaths[-1].tangent(mpaths[-1].end(), r)
        ex, ey = tan.atend()
    else:
        ex, ey = mpaths[-1].atend()

    u = pyx.unit.length(1)
    dx, dy = ex / u, ey / u
    glyph_data["dx"] += +dx
    glyph_data["dy"] += -dy
    glyph_data['path'] = [
        {
            'd': m.returnSVGdata(),
            'length': m.arclen() / u
        } for m in mpaths
    ]
    bbox = _create_bbox(mpaths)
    glyph_data['top'] = bbox['top']
    glyph_data['bottom'] = bbox['bottom']
    glyph_data['left'] = bbox['left']
    glyph_data['right'] = bbox['right']

    if glyph_data["contour_func"] is not None:
        for m in mpaths:
            c = create_contour(m, taper_profile=glyph_data["contour_func"])
            glyph_data["clip_path"].append({"d": c.returnSVGdata()})
    del glyph_data["contour_func"]

    if len(glyph_data["tag"]) == 0:
        del glyph_data["tag"]

    return glyph_data


@lazy_func
def _compile_character_node(char_dict: dict) -> dict:
    """1文字分の辞書を解決・SVG変換する遅延ノード関数"""
    if char_dict.get('default_glyph'):
        _convert_paths_in_glyph(char_dict['default_glyph'])
    for g in char_dict.get('glyphs', []):
        _convert_paths_in_glyph(g)
    return char_dict


# ==========================================
# LazyRegistry ベースのビルダー群
# ==========================================

class ShorthandDefBuilder:
    def __init__(self, registry: LazyRegistry | None = None):
        self.reg = registry if registry is not None else reset_registry()
        self.dictionary: dict[str, Any] = {}
        # 同一キャラクターへの追記を動的に追跡するためのバッファ
        self._char_buffers: dict[str, LazyDict] = {}

    def root(self) -> ShorthandDefBuilder:
        return self

    def char(self, name: str, add_name_tag: bool = True) -> ShorthandCharBuilder:
        return ShorthandCharBuilder(self, name, add_name_tag)

    def mark(self, name: str, add_name_tag: bool = True) -> ShorthandCharBuilder:
        return ShorthandCharBuilder(self, name, add_name_tag, add_mark_tag=True)

    def path(self, name: str, path: Any) -> ShorthandDefBuilder:
        self.reg.register(f"path.{name}", path)
        return self

    def pmod(self, name1: str, name2: str, param: dict) -> ShorthandDefBuilder:
        return self.path(name1, pmod(name2, param, self.reg))

    def variable(self, **kwargs: Any) -> ShorthandDefBuilder:
        for k, v in kwargs.items():
            self.reg.register(f"variable.{k}", v)
        return self

    var = variable

    def word(self, index: str, *chars: str, avoid_list: bool = False) -> ShorthandDefBuilder:
        if avoid_list:
            self.dictionary[index] = chars[0]
        else:
            self.dictionary[index] = chars
        return self

    def _register_or_append_char(self, name: str, char_obj: Character) -> None:
        raw_dict = smart_asdict(char_obj)
        if name in self._char_buffers:
            buf = self._char_buffers[name]
            buf._data["tag"].update(raw_dict["tag"])
            buf._data["glyphs"].extend(raw_dict["glyphs"])
            buf._evaluated = False
        else:
            buf = LazyDict({
                "name": raw_dict["name"],
                "ascent": raw_dict["ascent"],
                "tag": set(raw_dict["tag"]),
                "default_glyph": raw_dict["default_glyph"],
                "glyphs": LazyList(raw_dict["glyphs"], name=f"char.{name}.glyphs"),
            }, name=f"char.{name}.raw")
            self._char_buffers[name] = buf
            # レジストリには SVG変換まで含めた遅延ノードとして登録
            self.reg.register(f"character.{name}", _compile_character_node(buf))
    def derive_char(
        self,
        word: str,
        reading: Optional[str] = None,
        name: Optional[str] = None,
        parent: str = "",
        transform: Optional[Callable[[Any], Any]] = None,
        ascent: Optional[Any] = None,
        model: Optional[Any] = None,
    ) -> "ShorthandCharBuilder":
        """親文字のデフォルトグリフとバリエーション群を引き継ぎ、遅延変換を適用して新しい文字を派生定義する"""
        if not parent:
            raise ValueError("derive_char() には parent（親文字の識別名）の指定が必須です。")

        base_name = name or (reading if reading else word)

        def lazy_transform(path_ref: Any) -> Any:
            if transform is None:
                return path_ref
            return lazy_func(transform)(path_ref)

        def apply_derived_glyph(g_data: dict, selector: str) -> None:
            raw_paths = g_data.get("path")
            path_items = raw_paths._items if hasattr(raw_paths, "_items") else (raw_paths or [])
            if not path_items:
                return

            g_builder = char_builder.glyph(selector)
            if len(path_items) == 1:
                derived_path_name = f"{base_name}.{selector}"
                self.path(derived_path_name, lazy_transform(path_items[0]))
                g_builder.path(derived_path_name)
            else:
                for idx, p_item in enumerate(path_items):
                    derived_path_name = f"{base_name}.{selector}.{idx}"
                    self.path(derived_path_name, lazy_transform(p_item))
                    g_builder.path(derived_path_name)

            if g_data.get("flick"):
                g_builder.flick(
                    r=g_data["flick_len"],
                    profile_func=g_data.get("contour_func"),
                )
            g_builder._flush()

        # 1. 辞書（dictionary）への単語・読み登録
        if reading:
            self.word(reading, base_name)
        if word:
            self.word(word, base_name)

        # 2. 派生文字のビルダーを初期化（ascent・modelを登録）
        char_builder = self.char(base_name)
        if ascent is not None:
            char_builder.ascent(ascent)
        if model is not None:
            char_builder.model(model)

        # 3. 親文字の default_glyph および全バリエーションを派生
        if parent in self._char_buffers:
            parent_buf = self._char_buffers[parent]

            # 3-1. default_glyph の派生
            raw_default = parent_buf._data.get("default_glyph")
            if raw_default:
                d_data = raw_default._data if hasattr(raw_default, "_data") else raw_default
                apply_derived_glyph(d_data, "default")
                # 後続の .glyph("default") による個別上書きを許可するためフラグをリセット
                char_builder.is_default_glyph_set = False

            # 3-2. バリエーション群の順序を保ったまま派生
            raw_glyphs = parent_buf._data.get("glyphs")
            glyph_items = raw_glyphs._items if hasattr(raw_glyphs, "_items") else (raw_glyphs or [])
            for g in glyph_items:
                g_data = g._data if hasattr(g, "_data") else g
                apply_derived_glyph(g_data, g_data["key"])

        return char_builder


    def build(self) -> dict[str, Any]:
        # 未定義参照がないか一括検証
        self.reg.validate()

        characters = {}
        for name in self._char_buffers:
            characters[name] = self.reg.compute(f"character.{name}")

        return {
            "character": characters,
            "dictionary": self.dictionary,
        }


class ShorthandCharBuilder:
    def __init__(self, parent: ShorthandDefBuilder, name: str, add_name_tag: bool = True, add_mark_tag: bool = False):
        self._char = Character(name, default_glyph=Glyph("default"))
        self.name = name
        self.parent = parent
        if add_name_tag:
            self.tag(camel_to_snake(self.name))
        if add_mark_tag:
            self.tag("mark")
        self.is_default_glyph_set = False

    def _flush(self) -> None:
        self.parent._register_or_append_char(self.name, self._char)

    def __getattr__(self, name: str):
        if hasattr(self.parent, name):
            def wrapper(*args, **kwargs):
                self._flush()
                return getattr(self.parent, name)(*args, **kwargs)
            return wrapper
        raise AttributeError(name)

    def tag(self, tag: str) -> ShorthandCharBuilder:
        self._char.tag.add(tag)
        return self

    def model(self, model: str) -> ShorthandCharBuilder:
        for tag in model2tags(model):
            self.tag(tag)
        return self

    def ascent(self, ascent: str | float | LazyNode) -> ShorthandCharBuilder:
        if isinstance(ascent, str):
            self._char.ascent = aref(ascent, self.parent.reg)
        else:
            self._char.ascent = ascent
        return self

    def glyph(self, key: str = "default") -> ShorthandGlyphBuilder:
        return ShorthandGlyphBuilder(self, key, ascent=self._char.ascent)

    def append_glyph(self, glyph: Glyph) -> None:
        if glyph.key == 'default':
            assert not self.is_default_glyph_set, f"{self.name}: default glyph is already set"
            self._char.default_glyph = glyph
            self.is_default_glyph_set = True
        else:
            self._char.glyphs.append(glyph)

    def variants(
        self, items: Mapping[str, Any] | Iterable[tuple[str, Any]]
    ) -> "ShorthandCharBuilder":
        """
        セレクタとパス（または pref() 参照）のペアを記述順に一括登録する。
        パス名は衝突を防ぐため、セレクタのインデックスを含めた '{char_snake}.{selector}' で登録する。
        """
        pairs = items.items() if isinstance(items, Mapping) else items
        base_name = camel_to_snake(self.name)

        for selector, path_or_ref in pairs:
            path_name = f"{base_name}.{selector}"
            if isinstance(path_or_ref, (LazyRef, LazyNode)) and not isinstance(path_or_ref, (Path, Point)):
                # すでに pref("...") 等で参照ノードが渡されている場合はそのまま利用
                target_ref = path_or_ref
            else:
                # 新しい Path 式（または LazyNode 演算結果）であればレジストリに登録
                self.parent.path(path_name, path_or_ref)
                target_ref = pref(path_name)

            self.glyph(selector).path(target_ref)._flush()

        return self



class ShorthandGlyphBuilder:
    def __init__(self, parent: ShorthandCharBuilder, key: str, ascent: Any = 0):
        self.parent = parent
        self.key = key
        self._glyph = Glyph(key, ascent=ascent)

    def _flush(self) -> None:
        self.parent.append_glyph(self._glyph)

    def __getattr__(self, name: str):
        if hasattr(Glyph, name):
            def wrapper(val):
                setattr(self._glyph, name, val)
                return self
            return wrapper
        if hasattr(self.parent, name):
            def func(*args, **kwargs):
                self._flush()
                return getattr(self.parent, name)(*args, **kwargs)
            return func
        raise AttributeError(name)

    def tag(self, tag: str) -> ShorthandGlyphBuilder:
        self._glyph.tag.add(tag)
        return self

    def model(self, model: str) -> ShorthandGlyphBuilder:
        for tag in model2tags(model):
            self._glyph.tag.add(tag)
        return self

    def offset(self, x: float, y: float = 0, a: float | None = None) -> ShorthandGlyphBuilder:
        if a is not None:
            z_rot = complex(x, y) * rect(1, radians(a))
            x, y = z_rot.real, z_rot.imag
        self._glyph.dx += +x
        self._glyph.dy += -y
        return self

    def flick(self, r: float = 1, profile_func: Callable = late_taper_profile()) -> ShorthandGlyphBuilder:
        self._glyph.contour_func = profile_func
        self._glyph.flick = True
        self._glyph.flick_len = r
        return self

    def path(self, path: str | Path | LazyNode) -> ShorthandGlyphBuilder:
        if isinstance(path, str):
            self._glyph.path.append(pref(path, self.parent.parent.reg))
        else:
            self._glyph.path.append(path)
        return self

    def pos(self, x: float | complex, y: float | None = None) -> ShorthandGlyphBuilder:
        if y is None:
            x, y = x.real, x.imag
        self._glyph.path.append({'d': 'M0 0', 'length': 0})
        self._glyph.dx = +x
        self._glyph.dy = -y
        self._glyph.ascent = 0
        self._glyph.top = y
        self._glyph.bottom = y
        self._glyph.left = x
        self._glyph.right = x
        return self

    def dot(self, x: float, y: float, r: float = 0.08) -> ShorthandGlyphBuilder:
        path = (
            z[x, y + r]@{0} >>
            z[x + r, y] >>
            z[x, y - r] >>
            z[x - r, y] >>
            {0}@z[x, y + r]
        )
        return self.path(path)

    def width(self, profile_func: Callable) -> ShorthandGlyphBuilder:
        self._glyph.contour_func = profile_func
        return self


# ==========================================
# 輪郭・共通パスヘルパー
# ==========================================

def create_contour(pyx_path, steps=20, max_width=0.45 / 2.0, taper_profile=linear_taper_profile()):
    total_length = pyx_path.arclen()
    pts1 = []
    pts2 = []

    for i in range(steps + 1):
        current_len = total_length * (i / steps)
        t = pyx_path.arclentoparam(current_len)

        w = max_width * taper_profile(i / steps)
        tan = pyx_path.tangent(t, w)
        ex, ey = tan.atend()
        x, y = tan.atbegin()
        tx, ty = ex - x, ey - y

        nx, ny = -ty, tx
        pts1.append((x + nx, y + ny))

        nx2, ny2 = ty, -tx
        pts2.append((x + nx2, y + ny2))

    me = [smoothknot(*pts1[0])]

    for pt in pts1[1:]:
        me.append(tensioncurve())
        me.append(smoothknot(*pt))

    for pt in pts2[::-1]:
        me.append(tensioncurve())
        me.append(smoothknot(*pt))

    tan = pyx_path.tangent(0, max_width)
    end = tan.atend()
    me.append(tensioncurve())
    me.append(smoothknot(-end[0], -end[1]))
    me.append(tensioncurve())

    return pyx.metapost.path.path(me)


