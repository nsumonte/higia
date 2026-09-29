#!/usr/bin/env python3
"""
patch_formato_nativo.py — canal <think> nativo de Qwen + arreglo del enmascarado.
================================================================================
Parchea el trainer CANÓNICO `~/higia/shared/train/SFT_stage1_v3.py`. Después hay
que regenerar el parcial (es un artefacto, no se edita a mano):

    python3 ~/higia/shared/tools/apply_partial_patch.py \
        --src ~/higia/shared/train/SFT_stage1_v3.py \
        --dst ~/higia/shared/train/SFT_stage1_partial.py

Idempotente, verifica anclajes, compila antes de escribir, respaldo fechado.
DRY-RUN por defecto.

QUÉ AGREGA: --response_format {markdown,native}
-----------------------------------------------
`markdown` es el DEFAULT y reproduce byte a byte lo que se entrenó hasta ahora,
así que ninguna corrida existente cambia de comportamiento.

    markdown : assistant\\n<think>\\n\\n</think>\\n\\n## Thinking\\n\\n{cot}\\n\\n## Final Response\\n\\n{resp}<|im_end|>
    native   : assistant\\n<think>\\n{cot}\\n</think>\\n\\n{resp}<|im_end|>

El formato markdown deja el canal de razonamiento nativo VACÍO (`<think>\\n\\n</think>`)
y luego reinventa el razonamiento como secciones markdown dentro del content. Son
dos estructuras de razonamiento superpuestas, y la de markdown no tiene ningún
prior en el modelo base. En SFT parcial (8 de 32 capas entrenables) el modelo no
tiene capacidad para sobrescribir el comportamiento preentrenado del canal, y se
le escapa: reemite `## Thinking` / `## Final Response` en bucle y no llega nunca
al `<|im_end|>`. El formato native, en cambio, usa el canal que el base ya sabe
abrir y cerrar, y `</think>` es un token único (248069), igual que `<|im_end|>`
(248046): la frontera razonamiento→respuesta es un solo token aprendido, no una
cadena de markdown que hay que reproducir carácter a carácter.

La plantilla de Qwen3.5 ya soporta este formato sin tocarla: acepta el
razonamiento embebido como `<think>...</think>` en el content y lo re-emite en el
canal (verificado: rinde idéntico a pasar `reasoning_content` por separado).

QUÉ ARREGLA: la frontera de labels estaba corrida un token
----------------------------------------------------------
`get_prompt` enmascaraba con `labels = [-100]*len(query_ids) + input_ids[len(query_ids):]`,
lo que supone que `encode(full_input)` empieza con `encode(query)`. **No es cierto.**
`query` termina en `<think>\\n` y `full_input` sigue con `\\n</think>`, y el BPE
fusiona los dos saltos de línea en un único token `\\n\\n`. Medido en el tokenizer
de Qwen3.5-9B: los prefijos divergen en la posición 10 de 11.

Consecuencia: la frontera cae DENTRO del bloque `</think>` y el conteo de tokens
enmascarados no corresponde al prompt real. Además el prompt de evaluación
(`add_generation_prompt=True`, sin `enable_thinking`) no coincidía con el prefijo
que el modelo vio en entrenamiento.

El parche tokeniza por construcción, cortando por STRING en vez de por tokens:

    query_ids = encode(query)
    resp_ids  = encode(full_input[len(query):])
    input_ids = query_ids + resp_ids

`full_input.startswith(query)` sí se cumple en ambos formatos (se verifica en
tiempo de ejecución y aborta si no), así que el prefijo supervisado queda siendo
EXACTAMENTE la secuencia de tokens que la evaluación le entrega al modelo. Aplica
a los dos formatos, no solo al nativo.
"""
import argparse
import datetime
import difflib
import os
import py_compile
import shutil
import tempfile

DESTINO = os.path.expanduser("~/higia/shared/train/SFT_stage1_v3.py")
SELLO = "# [FORMATO nativo]"

# ---------------------------------------------------------------- bloque 1
ANCLA_ARG = '''    parser.add_argument(
        "--system_prompt", type=str,'''
NUEVO_ARG = '''    parser.add_argument(
        "--response_format", type=str, default="markdown",
        choices=["markdown", "native"],
        help="markdown=## Thinking/## Final Response dentro del content (formato "
             "historico, canal <think> vacio); native=el razonamiento va DENTRO "
             "del canal <think>...</think> de Qwen y la respuesta queda como "
             "contenido normal. native es el idiomatico para Qwen3.5 y hace que "
             "la frontera razonamiento->respuesta sea un token unico aprendido.",
    )
    parser.add_argument(
        "--system_prompt", type=str,'''

# ---------------------------------------------------------------- bloque 2
ANCLA_INIT = """        self.max_seq_len = self.config.max_seq_len
        self.debug = 0"""
NUEVO_INIT = """        self.max_seq_len = self.config.max_seq_len
        self.debug = 0

        # [FORMATO nativo] markdown = comportamiento historico; native = canal
        # <think> de Qwen. getattr para que un config viejo siga funcionando.
        self.response_format = getattr(config, "response_format", "markdown")
        print(f"✓ response_format={self.response_format}")"""

# ---------------------------------------------------------------- bloque 3
ANCLA_RESP = '''    def get_response(self, da):
        if "Razonamiento_Complejo" in da and da["Razonamiento_Complejo"]:
            temp = "## Thinking\\n\\n{}\\n\\n## Final Response\\n\\n{}"
            return temp.format(da["Razonamiento_Complejo"], da["Respuesta"])
        else:
            return da["Respuesta"]'''
NUEVO_RESP = '''    def get_response(self, da):
        cot = da.get("Razonamiento_Complejo") or ""

        # [FORMATO nativo] el razonamiento va DENTRO del canal <think> de Qwen.
        # La plantilla de Qwen3.5 reconoce el <think>...</think> embebido en el
        # content y lo re-emite en el canal, asi que no hay que tocarla.
        # Sin CoT se emite el canal vacio explicito, que es lo que la plantilla
        # produce igual con enable_thinking=False: asi TODOS los ejemplos tienen
        # la misma estructura y el modelo nunca ve un prefijo ambiguo.
        if self.response_format == "native":
            if cot:
                return "<think>\\n{}\\n</think>\\n\\n{}".format(cot, da["Respuesta"])
            return "<think>\\n\\n</think>\\n\\n{}".format(da["Respuesta"])

        if cot:
            temp = "## Thinking\\n\\n{}\\n\\n## Final Response\\n\\n{}"
            return temp.format(cot, da["Respuesta"])
        return da["Respuesta"]'''

# ---------------------------------------------------------------- bloque 4
ANCLA_MASK = """        input_ids = self.tokenizer.encode(full_input, add_special_tokens=False)

        query = self.template.render(
            messages=[{"role": "user", "content": q}],
            bos_token=self.tokenizer.bos_token,
            eos_token=self.tokenizer.eos_token,
            system_message=self.system_prompt,
            add_generation_prompt=True,
        )
        query_ids = self.tokenizer.encode(query, add_special_tokens=False)

        labels = [-100] * len(query_ids) + input_ids[len(query_ids):]
        assert len(labels) == len(input_ids)"""
NUEVO_MASK = """        query = self.template.render(
            messages=[{"role": "user", "content": q}],
            bos_token=self.tokenizer.bos_token,
            eos_token=self.tokenizer.eos_token,
            system_message=self.system_prompt,
            add_generation_prompt=True,
        )

        # [FORMATO nativo] tokenizacion POR CONSTRUCCION. Antes se hacia
        # `labels = [-100]*len(query_ids) + input_ids[len(query_ids):]`, que
        # supone que encode(full_input) empieza con encode(query). No es cierto:
        # query termina en '<think>\\n' y full_input sigue con '\\n</think>', y el
        # BPE fusiona los dos saltos en un token '\\n\\n' -- los prefijos divergen
        # en la posicion 10 de 11 y la frontera de labels caia DENTRO de
        # </think>. Cortando por string y concatenando los ids, el prefijo
        # supervisado es exactamente la secuencia que la evaluacion entrega.
        if not full_input.startswith(query):
            raise ValueError(
                "[FORMATO] full_input no empieza con query; la plantilla cambio "
                "y el enmascarado de labels seria incorrecto.\\n"
                f"  query : {query[-80:]!r}\\n  full  : {full_input[:len(query)][-80:]!r}"
            )
        query_ids = self.tokenizer.encode(query, add_special_tokens=False)
        resp_ids = self.tokenizer.encode(full_input[len(query):],
                                        add_special_tokens=False)
        input_ids = query_ids + resp_ids
        labels = [-100] * len(query_ids) + resp_ids
        assert len(labels) == len(input_ids)"""

PARCHES = [
    ("argumento --response_format", ANCLA_ARG, NUEVO_ARG),
    ("response_format en el dataset", ANCLA_INIT, NUEVO_INIT),
    ("get_response con canal nativo", ANCLA_RESP, NUEVO_RESP),
    ("frontera de labels por construccion", ANCLA_MASK, NUEVO_MASK),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--destino", default=DESTINO)
    ap.add_argument("--aplicar", action="store_true")
    ap.add_argument("--revertir", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.destino):
        raise SystemExit(f"✗ no existe {args.destino}")

    carpeta, base = os.path.dirname(args.destino), os.path.basename(args.destino)
    marca = base + ".bak_formato_"

    if args.revertir:
        reps = sorted(f for f in os.listdir(carpeta) if f.startswith(marca))
        if not reps:
            raise SystemExit("✗ no hay respaldos de este parche que restaurar")
        shutil.copy2(os.path.join(carpeta, reps[-1]), args.destino)
        print(f"✓ restaurado desde {reps[-1]}")
        print("  regenera el parcial: python3 ~/higia/shared/tools/apply_partial_patch.py "
              "--src ~/higia/shared/train/SFT_stage1_v3.py "
              "--dst ~/higia/shared/train/SFT_stage1_partial.py --force")
        return

    original = open(args.destino).read()
    if SELLO in original:
        print(f"✓ {args.destino} ya está parcheado, no se hace nada (idempotente)")
        return

    faltan = [n for n, a, _ in PARCHES if original.count(a) != 1]
    if faltan:
        raise SystemExit("✗ anclajes ausentes o ambiguos, el trainer cambió: "
                         + ", ".join(faltan) + "\n  aborto sin escribir nada.")

    nuevo = original
    for _, ancla, rep in PARCHES:
        nuevo = nuevo.replace(ancla, rep, 1)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(nuevo)
        rt = tmp.name
    try:
        py_compile.compile(rt, doraise=True, cfile=rt + "c")
    except py_compile.PyCompileError as e:
        raise SystemExit(f"✗ el resultado no compila, no se escribe nada:\n{e}")
    finally:
        for f in (rt, rt + "c"):
            if os.path.exists(f):
                os.unlink(f)

    diff = list(difflib.unified_diff(original.splitlines(True), nuevo.splitlines(True),
                                     fromfile="antes", tofile="después", n=2))
    print("".join(diff))
    print(f"--- {len(PARCHES)} bloques")

    if not args.aplicar:
        print("\n(DRY-RUN: nada se escribió. Agrega --aplicar)")
        return

    respaldo = f"{args.destino}.bak_formato_{datetime.date.today().isoformat()}"
    if not os.path.exists(respaldo):
        shutil.copy2(args.destino, respaldo)
        print(f"\n✓ respaldo -> {respaldo}")
    with open(args.destino, "w") as fh:
        fh.write(nuevo)
    print(f"✓ parcheado {args.destino}")
    print("\nAHORA regenera el trainer parcial:")
    print("  python3 ~/higia/shared/tools/apply_partial_patch.py \\")
    print("      --src ~/higia/shared/train/SFT_stage1_v3.py \\")
    print("      --dst ~/higia/shared/train/SFT_stage1_partial.py --force")


if __name__ == "__main__":
    main()
