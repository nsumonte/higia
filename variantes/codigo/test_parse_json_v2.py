"""Casos de test de parse_json_v2 (python -I -m pytest test_parse_json_v2.py, o ejecutarlo)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_json_v2 import parse_json_v2

ECO = '{"menciones": ["mención literal", ...]}'


def test_eco_puro():
    # razona sin cerrar y copia la plantilla: v1 lo contaba como JSON válido
    t = 'Debo devolver {"menciones": ["mención literal", "mención literal"]}\n</think>\n\n' + \
        '{"menciones": ["mención literal", "mención literal"]}'
    assert parse_json_v2(t, "</think>")["motivo"] == "eco"
    assert parse_json_v2('{"menciones": ["mención literal", "mención literal", "mención literal"]}')["ok"] is False


def test_json_genuino():
    t = 'Pienso... el formato es ' + ECO + '\n</think>\n\n{"menciones": ["HTA", "síncope"]}'
    r = parse_json_v2(t, "</think>")
    assert r["ok"] and r["menciones"] == ["HTA", "síncope"] and r["motivo"] == "ok"
    # sin canal: se toma el último objeto genuino, no el eco previo
    r = parse_json_v2("RESPUESTA:\n" + ECO.replace("...", '"x"') + '\n{"menciones": ["DM"]}')
    assert r["ok"] and r["menciones"] == ["DM"]


def test_think_sin_cerrar():
    # borrador real dentro del razonamiento, pero nunca cerró el canal
    t = 'Las menciones serían {"menciones": ["HTA", "DM"]} pero espera, reviso'
    r = parse_json_v2(t, "</think>")
    assert not r["ok"] and r["motivo"] == "canal_sin_cerrar"


def test_respuesta_vacia():
    assert parse_json_v2("", "</think>")["motivo"] == "vacia"
    assert parse_json_v2("   \n", None)["motivo"] == "vacia"
    assert parse_json_v2("</think>\n\nNo encuentro menciones.", "</think>")["motivo"] == "sin_json"


def test_lista_vacia_genuina():
    r = parse_json_v2('ok\n</think>\n\n{"menciones": []}', "</think>")
    assert r["ok"] and r["menciones"] == [] and r["motivo"] == "ok"


def test_rescate_truncado():
    r = parse_json_v2('{"menciones": ["HTA", "síncope", "insuficiencia ca')
    assert r["ok"] and r["menciones"] == ["HTA", "síncope"] and r["motivo"] == "rescate_truncado"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("✓", k)
