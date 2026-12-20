"""Evaluación de distribución de tráfico mediante costos marginales.

El análisis considera una sola clase de tráfico por sentido. SL1 y SL3 se
modelan como segment lists ponderadas de un mismo candidate path de Policy-1.
El programa calcula los flujos óptimos; los pesos son únicamente la traducción
de esos flujos a proporciones de reparto:

    w_p = x_p / lambda

Para cada enlace e se emplea el costo de Bertsekas y Gallager:

    D_e(F_e) = F_e / (mu_e - F_e) + d_e * F_e

y su costo marginal:

    D'_e(F_e) = mu_e / (mu_e - F_e)^2 + d_e

Las capacidades se expresan en Mbit/s, los retardos de entrada en ms y las
tasas de tráfico en paquetes/s. El escenario principal restringe la
utilización de cada enlace al 80 % de su capacidad nominal.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar, root_scalar


BITS_PROMEDIO_PAQUETE = 1200*8  # 1200 bytes; no corresponde al MTU.
UTILIZACION_MAXIMA_PRINCIPAL = 0.80
TOLERANCIA_NUMERICA_PPS = 1e-7
CANTIDAD_PUNTOS_GRAFICA = 500
DIRECTORIO_RESULTADOS = Path("resultados_costos_marginales")
FACTOR_K=1000
UNIDAD_NOMBRE = "Gbps" if FACTOR_K == 1000 else "Mbps"


@dataclass(frozen=True)
class Enlace:
    nombre: str
    capacidad_mbps: float
    retardo_ms: float

    @property
    def capacidad_pps(self) -> float:
        if self.capacidad_mbps <= 0.0:
            raise ValueError(f"La capacidad de {self.nombre} debe ser positiva.")
        return self.capacidad_mbps * 1e6 / BITS_PROMEDIO_PAQUETE

    @property
    def retardo_s(self) -> float:
        if self.retardo_ms < 0.0:
            raise ValueError(f"El retardo de {self.nombre} no puede ser negativo.")
        return self.retardo_ms * 1e-3


@dataclass(frozen=True)
class Prueba:
    nombre: str
    tasa_inicial_kpps: float
    enlaces: Mapping[str, Enlace]
    rutas: Mapping[str, Sequence[str]]
    utilizacion_maxima: float = UTILIZACION_MAXIMA_PRINCIPAL


# Los retardos se encuentran en milisegundos. Por ejemplo, 0.25 ms = 250 us.
# SL1 y SL3 pertenecen a Policy-1 y atienden la misma clase de tráfico.
PE1_PE3_BASE = Prueba(
    nombre=f"PE1_a_PE3_compartido_40{UNIDAD_NOMBRE}",
    tasa_inicial_kpps=1.0/BITS_PROMEDIO_PAQUETE,
    enlaces={
        "PE1-P1": Enlace("PE1-P1", 40.0*FACTOR_K, 0.25),
        "P1-P3": Enlace("P1-P3", 100.0*FACTOR_K, 0.20),
        "PE1-P2": Enlace("PE1-P2", 20.0*FACTOR_K, 0.30),
        "P2-P3": Enlace("P2-P3", 100.0*FACTOR_K, 0.20),
        "P3-PE3": Enlace("P3-PE3", 40.0*FACTOR_K, 0.35),
    },
    rutas={
        "SL1": ("PE1-P1", "P1-P3", "P3-PE3"),
        "SL3": ("PE1-P2", "P2-P3", "P3-PE3"),
    },
)

PE1_PE3_ALTERNATIVO = replace(
    PE1_PE3_BASE,
    nombre=f"PE1_a_PE3_compartido_100{UNIDAD_NOMBRE}",
    enlaces={
        **PE1_PE3_BASE.enlaces,
        "P3-PE3": Enlace("P3-PE3", 100.0*FACTOR_K, 0.35),
    },
)

PE3_PE1_DISJUNTO = Prueba(
    nombre="PE3_a_PE1_rutas_disjuntas",
    tasa_inicial_kpps=1.0/BITS_PROMEDIO_PAQUETE,
    enlaces={
        "PE3-P3": Enlace("PE3-P3", 40.0*FACTOR_K, 0.25),
        "P3-P1": Enlace("P3-P1", 100.0*FACTOR_K, 0.40),
        "P1-PE1": Enlace("P1-PE1", 40.0*FACTOR_K, 0.25),
        "PE3-P4": Enlace("PE3-P4", 20.0*FACTOR_K, 0.25),
        "P4-P2": Enlace("P4-P2", 100.0*FACTOR_K, 0.40),
        "P2-PE1": Enlace("P2-PE1", 40.0*FACTOR_K, 0.25),
    },
    rutas={
        "SL1": ("PE3-P3", "P3-P1", "P1-PE1"),
        "SL3": ("PE3-P4", "P4-P2", "P2-PE1"),
    },
)

PRUEBAS: tuple[Prueba, ...] = (
    PE1_PE3_BASE,
    PE1_PE3_ALTERNATIVO,
    PE3_PE1_DISJUNTO,
)


def pps_a_mbps(tasa_pps: float | np.ndarray) -> float | np.ndarray:
    return tasa_pps * BITS_PROMEDIO_PAQUETE / 1e6


def validar_prueba(prueba: Prueba) -> None:
    if len(prueba.rutas) != 2:
        raise ValueError("El análisis está formulado para exactamente dos rutas.")
    if not 0.0 < prueba.utilizacion_maxima < 1.0:
        raise ValueError("La utilización máxima debe encontrarse entre 0 y 1.")
    usados = {enlace for ruta in prueba.rutas.values() for enlace in ruta}
    inexistentes = usados.difference(prueba.enlaces)
    if inexistentes:
        raise ValueError(f"Enlaces no definidos en {prueba.nombre}: {inexistentes}")
    for enlace in prueba.enlaces.values():
        _ = enlace.capacidad_pps
        _ = enlace.retardo_s


def matriz_incidencia(prueba: Prueba) -> tuple[list[str], list[str], np.ndarray]:
    nombres_enlaces = list(prueba.enlaces)
    nombres_rutas = list(prueba.rutas)
    indices = {nombre: i for i, nombre in enumerate(nombres_enlaces)}
    matriz = np.zeros((len(nombres_enlaces), len(nombres_rutas)))
    for j, nombre_ruta in enumerate(nombres_rutas):
        for nombre_enlace in prueba.rutas[nombre_ruta]:
            matriz[indices[nombre_enlace], j] = 1.0
    return nombres_enlaces, nombres_rutas, matriz


def vectores_enlace(
    prueba: Prueba,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    nombres_enlaces, nombres_rutas, incidencia = matriz_incidencia(prueba)
    capacidades = np.array(
        [prueba.enlaces[n].capacidad_pps for n in nombres_enlaces], dtype=float
    )
    retardos = np.array(
        [prueba.enlaces[n].retardo_s for n in nombres_enlaces], dtype=float
    )
    return nombres_enlaces, nombres_rutas, incidencia, capacidades, retardos


def capacidad_maxima_pps(prueba: Prueba) -> float:
    """Máxima demanda factible respetando la utilización operativa."""
    _, nombres_rutas, incidencia, capacidades, _ = vectores_enlace(prueba)
    limites_operativos = prueba.utilizacion_maxima * capacidades
    resultado = linprog(
        c=-np.ones(len(nombres_rutas)),
        A_ub=incidencia,
        b_ub=limites_operativos,
        bounds=[(0.0, None)] * len(nombres_rutas),
        method="highs",
    )
    if not resultado.success:
        raise RuntimeError(f"No se pudo calcular la capacidad: {resultado.message}")
    return float(-resultado.fun)


def costo_total(
    flujos_ruta: np.ndarray,
    incidencia: np.ndarray,
    capacidades: np.ndarray,
    retardos: np.ndarray,
) -> float:
    flujos_enlace = incidencia @ flujos_ruta
    holguras = capacidades - flujos_enlace
    if np.any(holguras <= 0.0):
        return np.inf
    return float(np.sum(flujos_enlace / holguras + retardos * flujos_enlace))


def costos_marginales_ruta(
    flujos_ruta: np.ndarray,
    incidencia: np.ndarray,
    capacidades: np.ndarray,
    retardos: np.ndarray,
) -> np.ndarray:
    flujos_enlace = incidencia @ flujos_ruta
    holguras = capacidades - flujos_enlace
    if np.any(holguras <= 0.0):
        return np.full(incidencia.shape[1], np.inf)
    marginal_enlace = capacidades / holguras**2 + retardos
    return incidencia.T @ marginal_enlace


def limites_alfa(
    demanda_pps: float,
    incidencia: np.ndarray,
    limites_operativos: np.ndarray,
) -> tuple[float, float]:
    """Obtiene los límites factibles de alfa para x1=alfa*lambda."""
    alfa_min, alfa_max = 0.0, 1.0
    for i in range(incidencia.shape[0]):
        a1, a2 = incidencia[i, 0], incidencia[i, 1]
        diferencia = a1 - a2
        termino = limites_operativos[i] / demanda_pps - a2
        if diferencia > 0.0:
            alfa_max = min(alfa_max, termino / diferencia)
        elif diferencia < 0.0:
            alfa_min = max(alfa_min, termino / diferencia)
        elif demanda_pps * a2 > limites_operativos[i] + TOLERANCIA_NUMERICA_PPS:
            raise RuntimeError(
                "La demanda supera el límite operativo del enlace compartido."
            )
    alfa_min = max(0.0, alfa_min)
    alfa_max = min(1.0, alfa_max)
    if alfa_min > alfa_max + 1e-12:
        raise RuntimeError(
            f"No existe una distribución factible para {demanda_pps:.6f} paquetes/s."
        )
    return alfa_min, alfa_max


def distribuir_demanda(
    prueba: Prueba, demanda_pps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Minimiza el costo total sin alterar posteriormente los flujos."""
    if demanda_pps <= 0.0:
        raise ValueError("La demanda debe ser positiva.")
    nombres_enlaces, _, incidencia, capacidades, retardos = vectores_enlace(prueba)
    limites_operativos = prueba.utilizacion_maxima * capacidades
    alfa_min, alfa_max = limites_alfa(
        demanda_pps, incidencia, limites_operativos
    )

    def construir_flujos(alfa: float) -> np.ndarray:
        x1 = alfa * demanda_pps
        return np.array([x1, demanda_pps - x1], dtype=float)

    def objetivo(alfa: float) -> float:
        return costo_total(
            construir_flujos(alfa), incidencia, capacidades, retardos
        ) / demanda_pps

    if np.isclose(alfa_min, alfa_max, atol=1e-14, rtol=0.0):
        mejor_alfa = 0.5 * (alfa_min + alfa_max)
    else:
        resultado = minimize_scalar(
            objetivo,
            bounds=(alfa_min, alfa_max),
            method="bounded",
            options={"xatol": 1e-13, "maxiter": 2_000},
        )
        if not resultado.success:
            raise RuntimeError(
                f"Optimización fallida para {prueba.nombre}: {resultado.message}"
            )
        candidatos = (alfa_min, float(resultado.x), alfa_max)
        mejor_alfa = min(candidatos, key=objetivo)

    flujos_ruta = construir_flujos(mejor_alfa)
    # No se redondean ni anulan flujos: se conserva x1 + x2 = lambda.
    flujos_enlace = incidencia @ flujos_ruta
    marginales = costos_marginales_ruta(
        flujos_ruta, incidencia, capacidades, retardos
    )
    costo = costo_total(flujos_ruta, incidencia, capacidades, retardos)

    if not np.isclose(flujos_ruta.sum(), demanda_pps, rtol=1e-12, atol=1e-7):
        raise RuntimeError("La solución no conserva la demanda total.")
    if np.any(flujos_enlace > limites_operativos + 1e-6):
        exceso = nombres_enlaces[int(np.argmax(flujos_enlace - limites_operativos))]
        raise RuntimeError(f"La solución excede el límite operativo de {exceso}.")
    return flujos_ruta, flujos_enlace, marginales, costo


def diferencia_marginal_con_segunda_ruta_inactiva(
    prueba: Prueba, demanda_pps: float
) -> float:
    """Calcula M_SL1(lambda,0)-M_SL3(lambda,0) sin imponer el límite del 80 %."""
    _, _, incidencia, capacidades, retardos = vectores_enlace(prueba)
    marginales = costos_marginales_ruta(
        np.array([demanda_pps, 0.0]), incidencia, capacidades, retardos
    )
    return float(marginales[0] - marginales[1])


def umbral_marginal_numerico_pps(prueba: Prueba) -> float | None:
    """Verifica el umbral marginal con una búsqueda de raíces, no con la malla."""
    validar_prueba(prueba)
    ruta_1 = next(iter(prueba.rutas.values()))
    limite_nominal = min(prueba.enlaces[e].capacidad_pps for e in ruta_1)
    inferior = 0.0
    superior = limite_nominal * (1.0 - 1e-10)
    g_inferior = diferencia_marginal_con_segunda_ruta_inactiva(prueba, inferior)
    if g_inferior >= 0.0:
        return 0.0
    g_superior = diferencia_marginal_con_segunda_ruta_inactiva(prueba, superior)
    if g_superior <= 0.0:
        return None
    resultado = root_scalar(
        lambda x: diferencia_marginal_con_segunda_ruta_inactiva(prueba, x),
        bracket=(inferior, superior),
        method="brentq",
        xtol=1e-8,
    )
    if not resultado.converged:
        raise RuntimeError(f"No convergió la búsqueda del umbral de {prueba.nombre}.")
    return float(resultado.root)


def umbral_formula_simplificada_pps(prueba: Prueba) -> float | None:
    """Aplica x*=mu-sqrt(k*mu/Delta d) bajo sus supuestos simplificados.

    Con capacidades del orden de Mbit/s, los términos 1/mu de SL3 pueden dejar
    de ser despreciables. Por ello, el resultado principal es la raíz numérica
    de la igualdad marginal completa y esta expresión se conserva únicamente
    para contrastar la aproximación analítica solicitada.
    """
    nombres_rutas = list(prueba.rutas)
    ruta_1 = set(prueba.rutas[nombres_rutas[0]])
    ruta_2 = set(prueba.rutas[nombres_rutas[1]])
    exclusivos_1 = ruta_1 - ruta_2
    if not exclusivos_1:
        return None
    mu = min(prueba.enlaces[e].capacidad_pps for e in exclusivos_1)
    k = sum(
        np.isclose(prueba.enlaces[e].capacidad_pps, mu) for e in exclusivos_1
    )
    d_1 = sum(prueba.enlaces[e].retardo_s for e in prueba.rutas[nombres_rutas[0]])
    d_2 = sum(prueba.enlaces[e].retardo_s for e in prueba.rutas[nombres_rutas[1]])
    delta_d = d_2 - d_1
    if delta_d <= 0.0:
        return 0.0
    return max(0.0, float(mu - np.sqrt(k * mu / delta_d)))


def umbral_incorporacion_operativo_pps(
    prueba: Prueba,
) -> tuple[float | None, str]:
    """Distingue el umbral marginal del impuesto por el límite operativo."""
    nombres_rutas = list(prueba.rutas)
    ruta_1 = prueba.rutas[nombres_rutas[0]]
    maximo_solo_ruta_1 = min(
        prueba.utilizacion_maxima * prueba.enlaces[e].capacidad_pps for e in ruta_1
    )
    umbral_marginal = umbral_marginal_numerico_pps(prueba)
    maximo_total = capacidad_maxima_pps(prueba)

    if umbral_marginal is not None and umbral_marginal <= maximo_solo_ruta_1:
        return umbral_marginal, "igualdad de costos marginales"
    if maximo_total > maximo_solo_ruta_1 + TOLERANCIA_NUMERICA_PPS:
        return maximo_solo_ruta_1, "límite operativo de SL1"
    return None, "el enlace compartido limita la demanda antes de incorporar SL3"


def ejecutar_prueba(
    prueba: Prueba, cantidad_puntos: int = CANTIDAD_PUNTOS_GRAFICA
) -> pd.DataFrame:
    validar_prueba(prueba)
    nombres_enlaces, nombres_rutas, _, _, _ = vectores_enlace(prueba)
    maximo = capacidad_maxima_pps(prueba)
    inicial = prueba.tasa_inicial_kpps * 1_000.0
    if inicial >= maximo:
        raise ValueError(
            f"La demanda inicial de {prueba.nombre} supera el rango operativo."
        )
    demandas = np.linspace(inicial, maximo, cantidad_puntos)
    umbral_operativo, _ = umbral_incorporacion_operativo_pps(prueba)
    if umbral_operativo is not None and inicial < umbral_operativo < maximo:
        demandas = np.unique(np.append(demandas, umbral_operativo))

    filas: list[dict[str, float | str | int]] = []
    for demanda in demandas:
        flujos_ruta, flujos_enlace, marginales, costo = distribuir_demanda(
            prueba, float(demanda)
        )
        tolerancia_activa = max(TOLERANCIA_NUMERICA_PPS, demanda * 1e-10)
        fila: dict[str, float | str | int] = {
            "prueba": prueba.nombre,
            "demanda_kpps": demanda / 1_000.0,
            "demanda_mbps": float(pps_a_mbps(demanda)),
            "costo_total": costo,
            "rutas_activas": int(np.count_nonzero(flujos_ruta > tolerancia_activa)),
        }
        for nombre, flujo, marginal in zip(nombres_rutas, flujos_ruta, marginales):
            fila[f"{nombre}_kpps"] = flujo / 1_000.0
            fila[f"{nombre}_mbps"] = float(pps_a_mbps(flujo))
            fila[f"{nombre}_peso"] = float(flujo / demanda)
            fila[f"{nombre}_marginal_s"] = float(marginal)
        for nombre, flujo in zip(nombres_enlaces, flujos_enlace):
            fila[f"flujo_{nombre}_mbps"] = float(pps_a_mbps(flujo))
            fila[f"utilizacion_{nombre}_pct"] = (
                100.0 * float(flujo) / prueba.enlaces[nombre].capacidad_pps
            )
        filas.append(fila)
    return pd.DataFrame(filas)


def ajustar_diferencia_retardo(prueba: Prueba, delta_ms: float) -> Prueba:
    """Ajusta un enlace exclusivo de SL3 para obtener el Delta d solicitado."""
    nombres_rutas = list(prueba.rutas)
    ruta_1 = prueba.rutas[nombres_rutas[0]]
    ruta_2 = prueba.rutas[nombres_rutas[1]]
    d_1 = sum(prueba.enlaces[e].retardo_ms for e in ruta_1)
    d_2 = sum(prueba.enlaces[e].retardo_ms for e in ruta_2)
    exclusivos_2 = [e for e in ruta_2 if e not in ruta_1]
    if not exclusivos_2:
        raise ValueError("SL3 no tiene un enlace exclusivo para ajustar el retardo.")
    elegido = exclusivos_2[0]
    nuevo_retardo = prueba.enlaces[elegido].retardo_ms + (d_1 + delta_ms - d_2)
    if nuevo_retardo < 0.0:
        raise ValueError("El Delta d solicitado produce un retardo negativo.")
    enlaces = dict(prueba.enlaces)
    enlaces[elegido] = replace(enlaces[elegido], retardo_ms=nuevo_retardo)
    return replace(prueba, enlaces=enlaces)


def ejecutar_sensibilidad() -> pd.DataFrame:
    """Evalúa Delta d, capacidad compartida y utilización máxima."""
    filas: list[dict[str, float | str]] = []
    for capacidad_compartida in (40.0, 100.0):
        for delta_ms in (0.05, 0.20, 0.50):
            for rho_max in (0.70, 0.75, 0.80):
                enlaces = dict(PE1_PE3_BASE.enlaces)
                enlaces["P3-PE3"] = replace(
                    enlaces["P3-PE3"], capacidad_mbps=capacidad_compartida
                )
                prueba = replace(
                    PE1_PE3_BASE,
                    nombre=(
                        f"sensibilidad_C{capacidad_compartida:.0f}_"
                        f"d{delta_ms:.2f}_rho{rho_max:.2f}"
                    ),
                    enlaces=enlaces,
                    utilizacion_maxima=rho_max,
                )
                prueba = ajustar_diferencia_retardo(prueba, delta_ms)
                simplificado = umbral_formula_simplificada_pps(prueba)
                numerico = umbral_marginal_numerico_pps(prueba)
                operativo, causa = umbral_incorporacion_operativo_pps(prueba)
                filas.append(
                    {
                        "capacidad_compartida_mbps": capacidad_compartida,
                        "delta_retardo_ms": delta_ms,
                        "utilizacion_maxima_pct": 100.0 * rho_max,
                        "umbral_formula_simplificada_mbps": (
                            np.nan
                            if simplificado is None
                            else float(pps_a_mbps(simplificado))
                        ),
                        "umbral_marginal_numerico_mbps": (
                            np.nan if numerico is None else float(pps_a_mbps(numerico))
                        ),
                        "umbral_operativo_mbps": (
                            np.nan if operativo is None else float(pps_a_mbps(operativo))
                        ),
                        "causa_incorporacion": causa,
                        "demanda_maxima_mbps": float(
                            pps_a_mbps(capacidad_maxima_pps(prueba))
                        ),
                    }
                )
    return pd.DataFrame(filas)


def graficar(resultados: pd.DataFrame, prueba: Prueba) -> None:
    estilos = {
        "SL1": {"linestyle": "-", "linewidth": 2.2},
        "SL3": {"linestyle": "--", "linewidth": 2.2},
    }

    figura, ejes = plt.subplots(1, 2, figsize=(12, 4.5))

    for nombre in prueba.rutas:
        ejes[0].plot(
            resultados["demanda_mbps"],
            resultados[f"{nombre}_mbps"],
            label=nombre,
            **estilos[nombre],
        )
        ejes[1].plot(
            resultados["demanda_mbps"],
            resultados[f"{nombre}_marginal_s"],
            label=nombre,
            **estilos[nombre],
        )

    titulo_prueba = prueba.nombre.replace("Mbps", " Mbit/s")

    ejes[0].set(
        xlabel="Demanda total (Mbit/s)",
        ylabel="Tráfico asignado (Mbit/s)",
        title=f"Distribución de tráfico: {titulo_prueba}",
    )
    ejes[1].set(
        xlabel="Demanda total (Mbit/s)",
        ylabel="Costo marginal (s)",
        title=f"Costos marginales: {titulo_prueba}",
    )

    umbral_pps, _ = umbral_incorporacion_operativo_pps(prueba)
    if umbral_pps is not None:
        umbral_mbps = float(pps_a_mbps(umbral_pps))
        for eje in ejes:
            eje.axvline(
                x=umbral_mbps,
                color="0.4",
                linestyle=":",
                linewidth=1.4,
                label=f"Umbral SL3: {umbral_mbps:.2f} Mbit/s",
            )

    for eje in ejes:
        eje.grid(visible=True, alpha=0.3, linestyle="--")
        eje.legend()

    figura.tight_layout()
    figura.savefig(
        DIRECTORIO_RESULTADOS / f"{prueba.nombre}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figura)

def imprimir_resumen(prueba: Prueba) -> None:
    numerico = umbral_marginal_numerico_pps(prueba)
    operativo, causa = umbral_incorporacion_operativo_pps(prueba)
    maximo = capacidad_maxima_pps(prueba)

    divisor = 1000.0 if FACTOR_K == 1000 else 1.0
    unidad = "Gbit/s" if FACTOR_K == 1000 else "Mbit/s"

    print(f"\n{prueba.nombre}")

    if numerico is None:
        print("  Umbral marginal numérico: no se alcanza.")
    else:
        print(f"  Umbral marginal numérico: {pps_a_mbps(numerico) / divisor:.6f} {unidad}.")

    if operativo is None:
        print(f"  SL3 no se incorpora: {causa}.")
    else:
        print(
            f"  Incorporación operativa de SL3: "
            f"{pps_a_mbps(operativo) / divisor:.6f} {unidad} ({causa})."
        )

    print(f"  Demanda máxima admisible: {pps_a_mbps(maximo) / divisor:.6f} {unidad}.")

def main() -> None:
  
    for nombre, ruta in PE1_PE3_BASE.rutas.items():
        retardos = [
        (enlace, PE1_PE3_BASE.enlaces[enlace].retardo_ms)
        for enlace in ruta
    ]
    total_ms = sum(retardo for _, retardo in retardos)


    DIRECTORIO_RESULTADOS.mkdir(parents=True, exist_ok=True)
    for prueba in PRUEBAS:
        resultados = ejecutar_prueba(prueba)
        resultados.to_csv(
            DIRECTORIO_RESULTADOS / f"{prueba.nombre}.csv", index=False
        )
        graficar(resultados, prueba)
        imprimir_resumen(prueba)

    sensibilidad = ejecutar_sensibilidad()
    sensibilidad.to_csv(
        DIRECTORIO_RESULTADOS / "analisis_sensibilidad.csv", index=False
    )
    print(
        f"\nResultados guardados en: {DIRECTORIO_RESULTADOS.resolve()}"
    )


if __name__ == "__main__":
    main()
