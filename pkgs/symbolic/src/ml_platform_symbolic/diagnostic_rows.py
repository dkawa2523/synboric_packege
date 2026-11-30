"""Row projections of saved observation and candidate tables for diagnostic figures."""
from collections.abc import Sequence
import math


class DiagnosticRows(Sequence):
    def __init__(self, observations, candidates, binding, candidate_id, partition):
        self.observations = observations
        self.candidates = candidates
        self.binding = binding
        self.candidate_id = candidate_id
        self.partition = partition
        if (len(observations) != binding["count"] or type(binding["start"]) is not int
                or binding["start"] < 0 or binding["start"] + len(observations) > len(candidates)):
            raise ValueError("Diagnostic columns do not cover their declared observations")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        binding = self.binding
        return diagnostic_row(self.observations[i], self.candidates[binding["start"] + i],
                              binding, self.candidate_id, self.partition, i)


def diagnostic_row(observation, candidate, binding, candidate_id, partition, index):
    if (observation["point_index"] != index or candidate["point_index"] != index
            or candidate["candidate_id"] != candidate_id or candidate["partition"] != partition
            or candidate["observation_table"] != binding["observations"]):
        raise ValueError("Diagnostic figure differs from its saved subject, partition or observation order")
    kind = binding["ordinate"]
    row = {**observation, **{key: candidate[key] for key in
           ("candidate_id", "method", "partition", "unit", "predicted", "working_prediction_valid")}}
    row.update(series=candidate_id, x=observation["observed"] if kind == "prediction" else candidate["predicted"],
               y=candidate["predicted"] if kind == "prediction" else candidate["residual"],
               valid=candidate[kind + "_valid"], plotted=candidate[kind + "_plotted"],
               plot_reason=candidate[kind + "_reason"])
    if "original_input" in row:
        row["source_readings"] = {"inputs": row.pop("original_input"), "input_units": row.pop("original_input_units"),
                                  "target_column": row.pop("target_column"), "target": row.pop("original_target"),
                                  "target_unit": row.pop("original_target_unit")}
        row.pop("input_invalid_reason", None)
    if "train_range" in candidate:
        row["train_range"] = candidate["train_range"]
    reason = row.pop("coordinate_reason", None)
    if not row["plotted"] and not row["working_prediction_valid"] and reason is not None:
        row["input_invalid_reason"] = reason
    if "input_column" in binding:
        name = binding["input_column"]
        value = row["inputs"][name]
        valid = row["valid"] and row.get("input_coordinates_valid") is not False and finite(value)
        row.update(x=value, input_column=name, input_unit=binding["input_unit"], plotted=bool(valid and finite(row["y"])))
        if not valid and not row["plot_reason"]:
            row["plot_reason"] = "Saved public input is unavailable"
    return row


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def candidate_values(saved, residual, observations, identifier, role, method, unit, table_id):
    for i, obs in enumerate(observations):
        predicted = saved["predicted"][i]
        valid = saved["valid"][i]
        values = dict(candidate_id=identifier, partition=role, method=method, unit=unit, point_index=i,
                      observation_table=table_id, predicted=predicted, working_prediction_valid=valid)
        if "train_range" in saved:
            values["train_range"] = saved["train_range"][i]
        for kind in ("prediction", "residual"):
            if kind == "prediction":
                x, y, ok = obs["observed"], predicted, valid
            elif residual:
                x, y, ok = predicted, residual["y"][i], residual["valid"][i]
                values["residual"] = y
            else:
                continue
            plotted = ok is True and finite(x) and finite(y)
            reason = None
            if not plotted:
                if not valid:
                    reason = ("Saved observation input is invalid" if obs.get("input_coordinates_valid") is False
                              else "Saved point prediction is invalid")
                elif not ok:
                    reason = "Saved residual is invalid"
                else:
                    reason = ((residual or {}).get("display_reason") if kind == "residual" else None
                              ) or saved.get("display_reason") or "Missing or nonfinite saved coordinate"
            values.update({kind + "_valid": ok, kind + "_plotted": plotted, kind + "_reason": reason})
        yield values
