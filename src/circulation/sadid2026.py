from __future__ import annotations

from typing import Callable, Any
from pathlib import Path

import numpy as np

from . import base
from . import units

mL = units.ureg("mL")
mmHg = units.ureg("mmHg")
s = units.ureg("s")


def list2array(lst):
    if hasattr(lst, "__len__"):
        # Turn the object into a numpy array
        return np.array(lst)
    else:
        return lst


class Sadid2026(base.CirculationModel):
    """
    Closed loop circulation model from Sadid et al. [3]_.
     
    Uses model from Regazzoni et al. [2]_ as the starting point.

    .. [2] F. Regazzoni, M. Salvador, P. C. Africa, M. Fedele, L. Dede', A. Quarteroni,
        "A cardiac electromechanics model coupled with a lumped parameters model for
        closed-loop blood circulation. Part I: model derivation", arXiv (2020)
        https://arxiv.org/abs/2011.15040

    .. [3] S., M. J. Eden, F. U., M. K. Gomez, S. Januszko, H. Burkart, L. P. Neff,
      T. K. Williams, J. E. Jordan, E. Rahbar,  C. A. Figueroa,
      "Calibration of a Closed-loop Model of Porcine Aortic Hemodynamics during
        Hemorrhage", bioRXiv (2026) 
        https://www.biorxiv.org/content/10.64898/2026.01.30.702699v1

    Parameters
    ----------
    parameters : dict[str, Any] | None, optional
        Parameters used in the model, by default None which uses the default parameters
    p_LV_func : Callable[[float, float], float] | None, optional
        Optional function to calculate the pressure in the LV, by default None.
        The function should take the volume in the LV as the first argument and
        the time as the second argument, and return the pressure in the LV
    add_units : bool, optional
        Add units to the parameters, by default False. Note that adding units
        will drastically slow down the simulation, so it is recommended to
        use this only for testing purposes.
    callback : base.CallBack | None, optional
        Optional callback function, by default None. The callback function takes
        three arguments: the model, the current time, and a boolean flag `save`
        which indicates if the current state should be saved.
    verbose : bool, optional
        Print additional information, by default False
    comm : mpi4py.MPI_InterComm optional
        MPI communicator, by default None
    outdir : Path, optional
        Output directory, by default Path("results-sadid")
    initial_state : dict[str, float] | None, optional
        Initial state of the model, by default None which uses the default initial state
    """

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        p_LV: Callable[[float, float], float] | None = None,
        add_units=False,
        callback: base.CallBack | None = None,
        verbose: bool = False,
        comm=None,
        outdir: Path = Path("results-sadid"),
        initial_state: dict[str, float] | None = None,
        reset_callback: base.CallBack | None = None,
    ):
        super().__init__(
            parameters,
            add_units=add_units,
            callback=callback,
            verbose=verbose,
            comm=comm,
            outdir=outdir,
            initial_state=initial_state,
            reset_callback=reset_callback,
        )
        chambers = self.parameters["chambers"]
        valves = self.parameters["valves"]

        if self._add_units:
            unit_R = 1 * mmHg * s / mL
            unit_p = 1 * mmHg
        else:
            unit_R = 1
            unit_p = 1

        self.R_MV = self._R(
            valves["MV"]["Rmin"], valves["MV"]["Rmax"], unit_R=unit_R, unit_p=unit_p
        )
        self.R_AV = self._R(
            valves["AV"]["Rmin"], valves["AV"]["Rmax"], unit_R=unit_R, unit_p=unit_p
        )

        self._E_LA = self.time_varying_elastance(**chambers["LA"])
        self.p_LA = lambda V, t: self._E_LA(t) * (V - chambers["LA"]["V0"])

        if p_LV is not None:
            self.p_LV = p_LV
            self._E_LV = lambda t: 1.0  # Dummy function, not used
        else:
            # Use default time varying elastance model
            self._E_LV = self.time_varying_elastance(**chambers["LV"])
            self.p_LV = lambda V, t: self._E_LV(t) * (V - chambers["LV"]["V0"])

        self._initialize()

    @property
    def HR(self) -> float:
        return self.parameters["HR"]

    @staticmethod
    def default_parameters() -> dict[str, Any]:
        return {
            "HR": 1.25 * units.ureg("Hz"),
            "chambers": {
                "LA": {
                    "EA": 0.07 * mmHg / mL,
                    "EB": 0.18 * mmHg / mL,
                    "TC": 0.17 * s,
                    "TR": 0.17 * s,
                    "tC": 0.9 * s,
                    "V0": 4.0 * mL,
                },
                "LV": {
                    "EA": 4.482 * mmHg / mL,
                    "EB": 0.170 * mmHg / mL,
                    "TC": 0.25 * s,
                    "TR": 0.4 * s,
                    "tC": 0.1 * s,
                    "V0": 42.0 * mL,
                },
            },
            "valves": {
                "MV": {
                    "Rmin": 0.0075 * mmHg * s / mL,
                    "Rmax": 75006.2 * mmHg * s / mL,
                },
                "AV": {
                    "Rmin": 0.0075 * mmHg * s / mL,
                    "Rmax": 75006.2 * mmHg * s / mL,
                },
            },
            "circulation": {
                "SYS": {
                    "R_AR": 0.733 * mmHg * s / mL,
                    "C_AR": 1.372 * mL / mmHg,
                    "R_VEN": 0.32 * mmHg * s / mL,
                    "C_VEN": 11.363 * mL / mmHg,
                    "L_AR": 0.005 * mmHg * s**2 / mL,
                    "L_VEN": 0.0005 * mmHg * s**2 / mL,
                },
                "external": {
                    "start_withdrawal": 0.0 * s,
                    "end_withdrawal": 0.0 * s,
                    "start_infusion": 0.0 * s,
                    "end_infusion": 0.0 * s,
                    "flow_withdrawal": 0.0 * mL / s,
                    "flow_infusion": 0.0 * mL / s,
                },
            },
        }

    @staticmethod
    def default_initial_conditions() -> dict[str, float]:
        return {
            "V_LA": 87.183 * mL,
            "V_LV": 118.520 * mL,
            "p_AR_SYS": 87.675 * mmHg,
            "p_VEN_SYS": 35.898 * mmHg,
            "Q_AR_SYS": 71.104 * mL / s,
            "Q_VEN_SYS": 94.039 * mL / s,
            "Q_AR_PUL": 94.084 * mL / s,
            "Q_VEN_PUL": 473.279 * mL / s,
        }

    @staticmethod
    def var_names() -> list[str]:
        return ["p_LA", "p_LV", "Q_MV", "Q_AV", "I_ext"]

    @staticmethod
    def state_names():
        return [
            "V_LA",
            "V_LV",
            "p_AR_SYS",
            "p_VEN_SYS",
            "Q_AR_SYS",
            "Q_VEN_SYS",
        ]

    def update_static_variables(self, t, y):
        V_LA = y[0]
        V_LV = y[1]
        p_AR_SYS = y[2]
        # p_VEN_SYS = y[3]
        # Q_AR_SYS = y[4]
        # Q_VEN_SYS = y[5]

        var = self._get_var(t)

        p_LV = self.p_LV(V_LV, t)
        p_RV = self.p_RV(V_RV, t)

        var[0] = self.p_LA(V_LA, t)
        var[1] = p_LV
        var[2] = self.flux_through_valve(var[0], var[1], self.R_MV)
        var[3] = self.flux_through_valve(var[1], p_AR_SYS, self.R_AV)
        var[4] = base.external_blood(**self.parameters["circulation"]["external"], t=t)
        return var

    def rhs(self, t, y):
        # V_LA = y[0]
        # V_LV = y[1]
        p_AR_SYS = y[2]
        p_VEN_SYS = y[3]
        Q_AR_SYS = y[4]
        Q_VEN_SYS = y[5]

        var = self.update_static_variables(t, y)

        p_LA = var[0]
        # p_LV = var[1]
        Q_MV = var[2]
        Q_AV = var[3]
        I_ext = var[4]

        C_VEN_SYS = self.parameters["circulation"]["SYS"]["C_VEN"]
        C_AR_SYS = self.parameters["circulation"]["SYS"]["C_AR"]
        R_AR_SYS = self.parameters["circulation"]["SYS"]["R_AR"]
        R_VEN_SYS = self.parameters["circulation"]["SYS"]["R_VEN"]
        L_AR_SYS = self.parameters["circulation"]["SYS"]["L_AR"]
        L_VEN_SYS = self.parameters["circulation"]["SYS"]["L_VEN"]

        self.dy[0] = Q_VEN_SYS - Q_MV
        self.dy[1] = Q_MV - Q_AV
        self.dy[2] = (Q_AV - Q_AR_SYS) / C_AR_SYS
        self.dy[3] = (Q_AR_SYS - Q_VEN_SYS + I_ext) / C_VEN_SYS
        self.dy[4] = -((R_AR_SYS * Q_AR_SYS + p_VEN_SYS - p_AR_SYS) / L_AR_SYS)
        self.dy[5] = -((R_VEN_SYS * Q_VEN_SYS + p_LA - p_VEN_SYS) / L_VEN_SYS)

        return self.dy

    @property
    def volumes(self):
        return type(self).compute_volumes(self.parameters, self.state)

    @staticmethod
    def compute_volumes(parameters, state):
        C_VEN_SYS = parameters["circulation"]["SYS"]["C_VEN"]
        C_AR_SYS = parameters["circulation"]["SYS"]["C_AR"]

        volumes = {
            "V_LA": state[0],
            "V_LV": state[1],
            "V_AR_SYS": C_AR_SYS * state[2],
            "V_VEN_SYS": C_VEN_SYS * state[3],
        }

        volumes["Heart"] = volumes["V_LA"] + volumes["V_LV"]
        volumes["SYS"] = volumes["V_AR_SYS"] + volumes["V_VEN_SYS"]
        volumes["Total"] = volumes["Heart"] + volumes["SYS"]
        return volumes

    @property
    def pressures(self) -> dict[str, float]:
        return {
            "p_LA": self.var[0],
            "p_LV": self.var[1],
            "p_AR_SYS": self.state[4],
            "p_VEN_SYS": self.state[5],
        }

    @property
    def flows(self) -> dict[str, float]:
        return {
            "Q_MV": self.var[2],
            "Q_AV": self.var[3],
            "Q_AR_SYS": self.state[6],
            "Q_VEN_SYS": self.state[7],
        }
