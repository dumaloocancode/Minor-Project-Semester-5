import argparse
import json
import os
import platform
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def buildGeometry(width, height):
    sx, sy = width / 1280.0, height / 720.0
    yTop, yBot = int(round(540 * sy)), int(round(700 * sy))
    yBand0, yBand1 = int(round(520 * sy)), int(round(705 * sy))

    roiV1Pts = np.array([
        [0, height - 1],
        [width - 1, height - 1],
        [int(round(0.5104 * width)), int(round(0.6111 * height))],
        [int(round(0.4688 * width)), int(round(0.6111 * height))],
    ], dtype = np.int32)
    roiV1Mask = np.zeros((height, width), dtype = np.uint8)
    cv2.fillPoly(roiV1Mask, [roiV1Pts], 255)

    roiV2Pts = np.array([
        [int(round(0.21 * width)), yBot],
        [int(round(0.76 * width)), yBot],
        [int(round(0.575 * width)), yTop],
        [int(round(0.435 * width)), yTop],
    ], dtype = np.int32)
    roiV2Band = np.zeros((yBand1 - yBand0, width), dtype = np.uint8)
    ptsBand = roiV2Pts.copy()
    ptsBand[:, 1] -= yBand0
    cv2.fillPoly(roiV2Band, [ptsBand], 255)

    bew = max(160, int(round(320 * sx)))
    beh = max(120, int(round(240 * sy)))
    srcFull = np.float32([
        [565 * sx, 550 * sy],
        [725 * sx, 550 * sy],
        [930 * sx, 700 * sy],
        [305 * sx, 700 * sy],
    ])
    srcBand = srcFull.copy()
    srcBand[:, 1] -= yBand0
    dstBev = np.float32([
        [75 * (bew / 320.0), 0],
        [245 * (bew / 320.0), 0],
        [245 * (bew / 320.0), beh],
        [75 * (bew / 320.0), beh],
    ])
    mIpmBand = cv2.getPerspectiveTransform(srcBand, dstBev)
    mInvFull = cv2.getPerspectiveTransform(dstBev, srcFull)

    kw = max(15, int(round(35 * sx)) | 1)
    tophatKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))

    return {
        "W": width, "H": height, "sx": sx, "sy": sy,
        "yTop": yTop, "yBot": yBot, "yBand0": yBand0, "yBand1": yBand1,
        "roiV1Mask": roiV1Mask, "roiV2Band": roiV2Band,
        "bew": bew, "beh": beh, "mIpmBand": mIpmBand, "mInvFull": mInvFull,
        "tophatKernel": tophatKernel,
    }


def extractPhotometricBand(frame, g, adaptive = False):
    band = frame[g["yBand0"]:g["yBand1"], :]
    lightness = cv2.cvtColor(band, cv2.COLOR_BGR2HLS)[:, :, 1]
    tophat = cv2.morphologyEx(lightness, cv2.MORPH_TOPHAT, g["tophatKernel"])

    if adaptive:
        x0, x1 = int(0.23 * g["W"]), int(0.74 * g["W"])
        medL = float(np.median(lightness[:, x0:x1]))
        lFloor = max(45.0, min(105.0, medL * 1.15))
        thFloor = max(14.0, min(26.0, medL * 0.24))
    else:
        lFloor, thFloor = 105.0, 26.0

    whiteMask = (tophat > thFloor) & (lightness > lFloor)
    labB = cv2.cvtColor(band, cv2.COLOR_BGR2LAB)[:, :, 2]
    yellowMask = (labB > 150) & (lightness > lFloor * 0.9)
    sobelX = np.abs(cv2.Sobel(lightness, cv2.CV_16S, 1, 0, ksize = 3))
    gradMask = (sobelX > max(16.0, thFloor)) & (tophat > thFloor * 0.55)

    combined = ((whiteMask | yellowMask | gradMask).astype(np.uint8)) * 255
    return cv2.bitwise_and(combined, g["roiV2Band"])


def runHLaneV1Frame(frame, g):
    w, sx = g["W"], g["sx"]
    t0 = time.perf_counter()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    t1 = time.perf_counter()

    masked = cv2.bitwise_and(edges, g["roiV1Mask"])
    minLen = max(8, int(round(15 * sx)))
    maxGap = max(10, int(round(20 * sx)))
    lines = cv2.HoughLinesP(masked, rho = 2, theta = np.pi / 180, threshold = 15,
                            minLineLength = minLen, maxLineGap = maxGap)
    t2 = time.perf_counter()

    leftPts, rightPts = [], []
    if lines is not None:
        for seg in lines:
            x1, y1, x2, y2 = seg[0]
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if -1.8 < slope < -0.35 and max(x1, x2) < w * 0.56:
                leftPts.append((slope, y1 - slope * x1))
            elif 0.35 < slope < 1.8 and min(x1, x2) > w * 0.48:
                rightPts.append((slope, y1 - slope * x1))

    lFit = np.mean(leftPts, axis = 0) if leftPts else None
    rFit = np.mean(rightPts, axis = 0) if rightPts else None
    t3 = time.perf_counter()

    xlBot = (g["yBot"] - lFit[1]) / lFit[0] if lFit is not None else np.nan
    xrBot = (g["yBot"] - rFit[1]) / rFit[0] if rFit is not None else np.nan
    xlTop = (g["yTop"] - lFit[1]) / lFit[0] if lFit is not None else np.nan
    xrTop = (g["yTop"] - rFit[1]) / rFit[0] if rFit is not None else np.nan
    valid = (lFit is not None) and (rFit is not None) and (150 * sx < xrBot - xlBot < 850 * sx) and (xrTop > xlTop)

    return {
        "dual": bool(valid), "raw_dual": bool(valid),
        "xl_bot": float(xlBot), "xr_bot": float(xrBot),
        "xl_top": float(xlTop), "xr_top": float(xrTop),
        "edge_px": int(np.count_nonzero(masked)),
        "t_pre": (t1 - t0) * 1000.0, "t_hough": (t2 - t1) * 1000.0, "t_fit": (t3 - t2) * 1000.0,
        "t_tot": (t3 - t0) * 1000.0,
    }


class HLaneV2:
    def __init__(self, g, alpha = 0.25, maxMiss = 12, adaptive = False):
        self.g = g
        self.alpha = alpha
        self.maxMiss = maxMiss
        self.adaptive = adaptive
        self.lEma = None
        self.rEma = None
        self.lMiss = 0
        self.rMiss = 0

    def step(self, frame):
        g = self.g
        sx = g["sx"]
        t0 = time.perf_counter()
        maskBand = extractPhotometricBand(frame, g, adaptive = self.adaptive)
        t1 = time.perf_counter()

        minLen = max(8, int(round(16 * sx)))
        maxGap = max(12, int(round(25 * sx)))
        lines = cv2.HoughLinesP(maskBand, rho = 2, theta = np.pi / 180, threshold = 18,
                                minLineLength = minLen, maxLineGap = maxGap)
        t2 = time.perf_counter()

        lM, lB, lW, rM, rB, rW = [], [], [], [], [], []
        if lines is not None:
            for seg in lines:
                x1, y1, x2, y2 = seg[0]
                y1 += g["yBand0"]
                y2 += g["yBand0"]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.35:
                    continue
                segLen = float(np.hypot(x2 - x1, y2 - y1))
                intercept = y1 - slope * x1
                xBot = (g["yBot"] - intercept) / slope
                if -1.5 < slope < -0.35 and 240 * sx < xBot < 620 * sx:
                    lM.append(slope); lB.append(intercept); lW.append(segLen)
                elif 0.40 < slope < 1.8 and 660 * sx < xBot < 1020 * sx:
                    rM.append(slope); rB.append(intercept); rW.append(segLen)

        rawL, rawR = len(lW) > 0, len(rW) > 0
        if rawL:
            curL = np.array([np.average(lM, weights = lW), np.average(lB, weights = lW)])
            self.lEma = curL if self.lEma is None else self.alpha * curL + (1.0 - self.alpha) * self.lEma
            self.lMiss = 0
        else:
            self.lMiss += 1

        if rawR:
            curR = np.array([np.average(rM, weights = rW), np.average(rB, weights = rW)])
            self.rEma = curR if self.rEma is None else self.alpha * curR + (1.0 - self.alpha) * self.rEma
            self.rMiss = 0
        else:
            self.rMiss += 1

        t3 = time.perf_counter()
        validL = self.lEma is not None and self.lMiss <= self.maxMiss
        validR = self.rEma is not None and self.rMiss <= self.maxMiss
        xlBot = (g["yBot"] - self.lEma[1]) / self.lEma[0] if validL else np.nan
        xrBot = (g["yBot"] - self.rEma[1]) / self.rEma[0] if validR else np.nan
        xlTop = (g["yTop"] - self.lEma[1]) / self.lEma[0] if validL else np.nan
        xrTop = (g["yTop"] - self.rEma[1]) / self.rEma[0] if validR else np.nan

        return {
            "dual": bool(validL and validR), "raw_dual": bool(rawL and rawR),
            "xl_bot": float(xlBot), "xr_bot": float(xrBot),
            "xl_top": float(xlTop), "xr_top": float(xrTop),
            "mask_px": int(np.count_nonzero(maskBand)),
            "t_pre": (t1 - t0) * 1000.0, "t_hough": (t2 - t1) * 1000.0, "t_fit": (t3 - t2) * 1000.0,
            "t_tot": (t3 - t0) * 1000.0,
        }


class HLaneV3:
    def __init__(self, g, alpha = 0.25, maxMiss = 12, adaptive = False):
        self.g = g
        self.alpha = alpha
        self.maxMiss = maxMiss
        self.adaptive = adaptive
        self.lPoly = None
        self.rPoly = None
        self.lMiss = 0
        self.rMiss = 0
        self.ymPerPix = 30.0 / g["beh"]
        self.xmPerPix = 3.7 / (170.0 * (g["bew"] / 320.0))

    def _fitSide(self, nzy, nzx, prevPoly, xDefault, margin):
        bew, beh = self.g["bew"], self.g["beh"]
        if prevPoly is not None:
            predX = prevPoly[0] * (nzy ** 2) + prevPoly[1] * nzy + prevPoly[2]
            sel = np.abs(nzx - predX) < margin
            ys, xs = nzy[sel], nzx[sel]
            if len(ys) >= 30 and (ys.max() - ys.min()) > beh * 0.15:
                return np.polyfit(ys, xs, 2), ys

        curX = xDefault
        lo = max(0, int(xDefault - bew * 0.18))
        hi = min(bew, int(xDefault + bew * 0.18))
        selBot = (nzy >= beh // 2) & (nzx >= lo) & (nzx < hi)
        if np.count_nonzero(selBot) > 15:
            curX = int(np.median(nzx[selBot]))

        nWin = 8
        winH = beh // nWin
        hw = max(16, int(round(28 * (bew / 320.0))))
        keptY, keptX = [], []
        for wi in range(nWin):
            yLo = beh - (wi + 1) * winH
            yHi = beh - wi * winH
            sel = (nzy >= yLo) & (nzy < yHi) & (nzx >= curX - hw) & (nzx < curX + hw)
            if np.count_nonzero(sel) >= 6:
                wy, wx = nzy[sel], nzx[sel]
                keptY.append(wy); keptX.append(wx)
                curX = int(np.mean(wx))

        if len(keptY) >= 2:
            ys = np.concatenate(keptY)
            xs = np.concatenate(keptX)
            if len(ys) >= 25 and (ys.max() - ys.min()) > beh * 0.15:
                return np.polyfit(ys, xs, 2), ys
        return None, np.array([])

    def _occupancy(self, ys):
        if len(ys) == 0:
            return 0.0
        bins = np.histogram(ys, bins = 16, range = (0, self.g["beh"]))[0]
        return float(np.mean(bins >= 2))

    def step(self, frame):
        g = self.g
        bew, beh = g["bew"], g["beh"]
        t0 = time.perf_counter()
        maskBand = extractPhotometricBand(frame, g, adaptive = self.adaptive)
        t1 = time.perf_counter()

        bev = cv2.warpPerspective(maskBand, g["mIpmBand"], (bew, beh), flags = cv2.INTER_NEAREST)
        t2 = time.perf_counter()

        nzy, nzx = bev.nonzero()
        margin = max(14, int(round(24 * (bew / 320.0))))
        lFit, lYs = self._fitSide(nzy, nzx, self.lPoly, int(round(75 * bew / 320.0)), margin)
        rFit, rYs = self._fitSide(nzy, nzx, self.rPoly, int(round(245 * bew / 320.0)), margin)

        if lFit is not None:
            xlChk = lFit[0] * (beh - 1) ** 2 + lFit[1] * (beh - 1) + lFit[2]
            if 5 < xlChk < bew * 0.50:
                self.lPoly = lFit if self.lPoly is None else self.alpha * lFit + (1.0 - self.alpha) * self.lPoly
                self.lMiss = 0
            else:
                self.lMiss += 1
        else:
            self.lMiss += 1

        if rFit is not None:
            xrChk = rFit[0] * (beh - 1) ** 2 + rFit[1] * (beh - 1) + rFit[2]
            if bew * 0.50 < xrChk < bew - 5:
                self.rPoly = rFit if self.rPoly is None else self.alpha * rFit + (1.0 - self.alpha) * self.rPoly
                self.rMiss = 0
            else:
                self.rMiss += 1
        else:
            self.rMiss += 1

        lOcc = self._occupancy(lYs)
        rOcc = self._occupancy(rYs)
        t3 = time.perf_counter()

        validL = self.lPoly is not None and self.lMiss <= self.maxMiss
        validR = self.rPoly is not None and self.rMiss <= self.maxMiss
        xlBot = xrBot = xlTop = xrTop = curvM = latOffsetM = np.nan

        if validL and validR:
            ptsBev = np.float32([
                [[self.lPoly[0] * beh ** 2 + self.lPoly[1] * beh + self.lPoly[2], beh]],
                [[self.rPoly[0] * beh ** 2 + self.rPoly[1] * beh + self.rPoly[2], beh]],
                [[self.lPoly[2], 0]],
                [[self.rPoly[2], 0]],
            ])
            ptsImg = cv2.perspectiveTransform(ptsBev, g["mInvFull"]).reshape(-1, 2)
            xlBot, xrBot = float(ptsImg[0, 0]), float(ptsImg[1, 0])
            xlTop, xrTop = float(ptsImg[2, 0]), float(ptsImg[3, 0])

            avgP = 0.5 * (self.lPoly + self.rPoly)
            aM = avgP[0] * self.xmPerPix / (self.ymPerPix ** 2)
            bM = avgP[1] * self.xmPerPix / self.ymPerPix
            yEval = beh * self.ymPerPix
            curvM = min(float(((1.0 + (2.0 * aM * yEval + bM) ** 2) ** 1.5) / max(abs(2.0 * aM), 1e-5)), 10000.0)
            laneCenter = 0.5 * (
                (self.lPoly[0] * beh ** 2 + self.lPoly[1] * beh + self.lPoly[2]) +
                (self.rPoly[0] * beh ** 2 + self.rPoly[1] * beh + self.rPoly[2])
            )
            latOffsetM = float((laneCenter - bew / 2.0) * self.xmPerPix)

        return {
            "dual": bool(validL and validR),
            "raw_dual": bool((lFit is not None) and (rFit is not None)),
            "xl_bot": xlBot, "xr_bot": xrBot, "xl_top": xlTop, "xr_top": xrTop,
            "l_occ": lOcc, "r_occ": rOcc, "curv_m": curvM, "lat_offset_m": latOffsetM,
            "l_poly": None if self.lPoly is None else self.lPoly.copy(),
            "r_poly": None if self.rPoly is None else self.rPoly.copy(),
            "t_pre": (t1 - t0) * 1000.0, "t_warp": (t2 - t1) * 1000.0, "t_fit": (t3 - t2) * 1000.0,
            "t_tot": (t3 - t0) * 1000.0,
        }


def summarizePipeline(recs, name, stageKeys):
    tTot = np.array([r["t_tot"] for r in recs])
    xl = np.array([r["xl_bot"] for r in recs])
    xr = np.array([r["xr_bot"] for r in recs])
    xc = 0.5 * (xl + xr)
    dXl = np.abs(np.diff(xl)); dXl = dXl[~np.isnan(dXl)]
    dXr = np.abs(np.diff(xr)); dXr = dXr[~np.isnan(dXr)]
    dXc = np.abs(np.diff(xc)); dXc = dXc[~np.isnan(dXc)]

    return {
        "pipeline": name,
        "frames": len(recs),
        "dual_lane_rate_pct": round(float(np.mean([r["dual"] for r in recs]) * 100.0), 2),
        "raw_dual_rate_pct": round(float(np.mean([r["raw_dual"] for r in recs]) * 100.0), 2),
        "mean_ms": round(float(np.mean(tTot)), 2),
        "p50_ms": round(float(np.percentile(tTot, 50)), 2),
        "p95_ms": round(float(np.percentile(tTot, 95)), 2),
        "p99_ms": round(float(np.percentile(tTot, 99)), 2),
        "fps": round(float(1000.0 / np.mean(tTot)), 1),
        "mean_lane_width_px": round(float(np.nanmean(xr - xl)), 1),
        "jitter_left_px": round(float(np.mean(dXl)), 2) if len(dXl) else None,
        "jitter_right_px": round(float(np.mean(dXr)), 2) if len(dXr) else None,
        "jitter_center_px": round(float(np.mean(dXc)), 2) if len(dXc) else None,
        "p95_jitter_center_px": round(float(np.percentile(dXc, 95)), 2) if len(dXc) else None,
        "stages_ms": {k: round(float(np.mean([r[k] for r in recs])), 3) for k in stageKeys},
    }


def corridorIoU(refQuad, predQuad, yTop, yBot):
    m1 = np.zeros((90, 160), dtype = np.uint8)
    m2 = np.zeros((90, 160), dtype = np.uint8)
    q1 = np.round(np.array([[refQuad[0], yBot], [refQuad[1], yBot], [refQuad[3], yTop], [refQuad[2], yTop]]) / 8.0).astype(np.int32)
    q2 = np.round(np.array([[predQuad[0], yBot], [predQuad[1], yBot], [predQuad[3], yTop], [predQuad[2], yTop]]) / 8.0).astype(np.int32)
    cv2.fillPoly(m1, [q1], 1)
    cv2.fillPoly(m2, [q2], 1)
    inter = np.count_nonzero(m1 & m2)
    union = np.count_nonzero(m1 | m2)
    return float(inter / max(union, 1))


def runStressTest(sampledFrames, g):
    w, h = g["W"], g["H"]
    yy, xx = np.mgrid[0:h, 0:w]
    diag = yy + 0.35 * xx
    shadowMask = (((diag > 680) & (diag < 725)) | ((diag > 780) & (diag < 820)) | ((diag > 875) & (diag < 915)))
    shadowBand = np.where(shadowMask, 0.42, 1.0).astype(np.float32)[:, :, None]
    gammaLut = np.array([np.clip(((i / 255.0) ** 2.2) * 255.0, 0, 255) for i in range(256)], dtype = np.uint8)
    rng = np.random.default_rng(42)

    def perturb(frame, mode):
        if mode == "Clean":
            return frame
        if mode == "Cast Shadows":
            return np.clip(frame.astype(np.float32) * shadowBand, 0, 255).astype(np.uint8)
        if mode == "Dusk (Gamma=2.2)":
            return cv2.LUT(frame, gammaLut)
        if mode == "Sensor Noise (sigma=22)":
            noise = rng.normal(0.0, 22.0, frame.shape).astype(np.float32)
            return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return frame

    modes = ["Clean", "Cast Shadows", "Dusk (Gamma=2.2)", "Sensor Noise (sigma=22)"]
    stressResults = {}
    refClean = {}
    keyOverlays = {}

    for mode in modes:
        v2 = HLaneV2(g, alpha = 0.35, maxMiss = 6, adaptive = True)
        v3 = HLaneV3(g, alpha = 0.35, maxMiss = 6, adaptive = True)
        mV1, mV2, mV3 = [], [], []
        for idx, frame in sampledFrames:
            fp = perturb(frame, mode)
            r1 = runHLaneV1Frame(fp, g)
            r2 = v2.step(fp)
            r3 = v3.step(fp)
            if mode == "Clean" and r3["dual"]:
                refClean[idx] = (r3["xl_bot"], r3["xr_bot"], r3["xl_top"], r3["xr_top"])
            if (mode == "Clean" and idx in (90, 480)) or (mode == "Cast Shadows" and idx == 750):
                keyOverlays[(mode, idx)] = (fp, r1, r2, r3)
            mV1.append((idx, r1))
            mV2.append((idx, r2))
            mV3.append((idx, r3))

        stressResults[mode] = {}
        for pname, mList in [("H-LANE v1", mV1), ("H-LANE v2", mV2), ("H-LANE v3", mV3)]:
            retPct = float(np.mean([r["dual"] for _, r in mList]) * 100.0)
            devs, ious = [], []
            for idx, r in mList:
                if r["dual"] and idx in refClean:
                    ref = refClean[idx]
                    pred = (r["xl_bot"], r["xr_bot"], r["xl_top"], r["xr_top"])
                    devs.append(0.5 * (abs(pred[0] - ref[0]) + abs(pred[1] - ref[1])))
                    ious.append(corridorIoU(ref, pred, g["yTop"], g["yBot"]))
            stressResults[mode][pname] = {
                "retention_pct": round(retPct, 2),
                "mean_boundary_dev_px": round(float(np.mean(devs)), 2) if devs else None,
                "corridor_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
            }
    return stressResults, keyOverlays


def saveFigures(outDir, summary, traces, keyOverlays, g):
    figDir = Path(outDir) / "lane_ieee_figures"
    figDir.mkdir(parents = True, exist_ok = True)

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9.2,
        "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    })
    cRed, cBlue, cGreen, cGold, cPurple = "#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7"

    def drawLinear(img, r, colorBgr):
        out = img.copy()
        if r["dual"]:
            pts = np.array([
                [int(r["xl_bot"]), g["yBot"]], [int(r["xl_top"]), g["yTop"]],
                [int(r["xr_top"]), g["yTop"]], [int(r["xr_bot"]), g["yBot"]],
            ], dtype = np.int32)
            ov = out.copy()
            cv2.fillPoly(ov, [pts], colorBgr)
            cv2.addWeighted(ov, 0.24, out, 0.76, 0, out)
            cv2.line(out, (int(r["xl_bot"]), g["yBot"]), (int(r["xl_top"]), g["yTop"]), colorBgr, 6)
            cv2.line(out, (int(r["xr_bot"]), g["yBot"]), (int(r["xr_top"]), g["yTop"]), colorBgr, 6)
        return cv2.cvtColor(out[380:715, 80:1200], cv2.COLOR_BGR2RGB)

    def drawCurve(img, r):
        out = img.copy()
        if r["dual"] and r["l_poly"] is not None and r["r_poly"] is not None:
            lp, rp = r["l_poly"], r["r_poly"]
            ys = np.linspace(0, g["beh"], 30)
            lx = lp[0] * ys ** 2 + lp[1] * ys + lp[2]
            rx = rp[0] * ys ** 2 + rp[1] * ys + rp[2]
            lImg = cv2.perspectiveTransform(np.float32(np.stack([lx, ys], axis = 1)).reshape(-1, 1, 2), g["mInvFull"]).reshape(-1, 2)
            rImg = cv2.perspectiveTransform(np.float32(np.stack([rx, ys], axis = 1)).reshape(-1, 1, 2), g["mInvFull"]).reshape(-1, 2)
            polyPts = np.vstack([lImg, rImg[::-1]]).astype(np.int32)
            ov = out.copy()
            cv2.fillPoly(ov, [polyPts], (115, 158, 0))
            cv2.addWeighted(ov, 0.28, out, 0.72, 0, out)
            cv2.polylines(out, [lImg.astype(np.int32)], False, (0, 220, 120), 6)
            cv2.polylines(out, [rImg.astype(np.int32)], False, (0, 220, 120), 6)
        return cv2.cvtColor(out[380:715, 80:1200], cv2.COLOR_BGR2RGB)

    # Fig 1: Visual Qualitative Comparison (3 scenarios x 3 pipelines)
    rowSpecs = [
        ("Straight\n(t = 3.0 s)", ("Clean", 90)),
        ("Curve & Merge\n(t = 16.0 s)", ("Clean", 480)),
        ("Cast Shadows\n(t = 25.0 s)", ("Cast Shadows", 750)),
    ]
    if all(k in keyOverlays for _, k in rowSpecs):
        fig, axes = plt.subplots(3, 3, figsize = (7.16, 4.1))
        colTitles = ["H-LANE v1 (Canny + Hough)", "H-LANE v2 (Photometric + EMA)", "H-LANE v3 (IPM + 2nd-Order Polyfit)"]
        for ri, (rLabel, kKey) in enumerate(rowSpecs):
            fp, r1, r2, r3 = keyOverlays[kKey]
            imgsRow = [drawLinear(fp, r1, (0, 94, 213)), drawLinear(fp, r2, (178, 114, 0)), drawCurve(fp, r3)]
            for ci in range(3):
                ax = axes[ri, ci]
                ax.imshow(imgsRow[ci])
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_linewidth(0.5)
                if ri == 0:
                    ax.set_title(colTitles[ci], fontsize = 7.9, fontweight = "bold")
                if ci == 0:
                    ax.set_ylabel(rLabel, fontsize = 7.3)
        fig.tight_layout(h_pad = 0.35, w_pad = 0.35)
        for ext in ["pdf", "png"]:
            fig.savefig(figDir / f"lane_fig1_visual_comparison.{ext}", dpi = 300, bbox_inches = "tight")
        plt.close(fig)

    # Fig 2: Per-Stage CPU Latency Breakdown & Multi-Resolution Scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (7.16, 2.75))
    s720 = summary["summary_720p"]
    names = ["H-LANE v1\n(Baseline)", "H-LANE v2\n(Photo+EMA)", "H-LANE v3\n(IPM+Poly)"]
    preMs = [s["stages_ms"]["t_pre"] for s in s720]
    midMs = [s["stages_ms"].get("t_hough", s["stages_ms"].get("t_warp", 0.0)) for s in s720]
    fitMs = [s["stages_ms"]["t_fit"] for s in s720]
    x = np.arange(3)
    ax1.bar(x, preMs, width = 0.52, color = cBlue, edgecolor = "black", lw = 0.4, label = "Preprocess / Mask")
    ax1.bar(x, midMs, bottom = preMs, width = 0.52, color = cRed, edgecolor = "black", lw = 0.4, label = "Hough Vote / IPM Warp")
    ax1.bar(x, fitMs, bottom = np.array(preMs) + np.array(midMs), width = 0.52, color = cGreen, edgecolor = "black", lw = 0.4, label = "Fit & Track")
    ax1.axhline(10.0, color = "black", ls = "--", lw = 1.0, label = "100 FPS Target (10.0 ms)")
    ax1.set_xticks(x); ax1.set_xticklabels(names, fontsize = 7.6)
    ax1.set_ylabel("Mean CPU Latency (ms / frame)")
    ax1.set_ylim(0, max(s["mean_ms"] for s in s720) * 1.28)
    ax1.set_title("(a) 720p Per-Stage CPU Latency Breakdown")
    ax1.legend(loc = "upper right", fontsize = 6.6, frameon = True)
    for i, s in enumerate(s720):
        ax1.text(i, s["mean_ms"] + max(s["mean_ms"] for s in s720) * 0.03,
                 f"{s['mean_ms']:.1f} ms\n({s['fps']:.0f} FPS)", ha = "center", fontsize = 7.0, fontweight = "bold")

    rs = summary["resolution_scaling"]
    rx = np.arange(3)
    resKeys = ["720p", "540p", "360p"]
    ax2.plot(rx, [rs[k]["H-LANE v1"]["fps"] for k in resKeys], "o-", color = cRed, lw = 1.8, ms = 5.5, label = "H-LANE v1")
    ax2.plot(rx, [rs[k]["H-LANE v2"]["fps"] for k in resKeys], "s-", color = cBlue, lw = 1.8, ms = 5.5, label = "H-LANE v2")
    ax2.plot(rx, [rs[k]["H-LANE v3"]["fps"] for k in resKeys], "^-", color = cGreen, lw = 1.8, ms = 6.0, label = "H-LANE v3")
    ax2.axhline(30.0, color = "black", ls = "--", lw = 1.1, label = "Real-Time (30 FPS)")
    ax2.set_xticks(rx); ax2.set_xticklabels(["720p\n(1280×720)", "540p\n(960×540)", "360p\n(640×360)"], fontsize = 7.5)
    ax2.set_ylabel("Throughput (CPU FPS)")
    maxFps = max(rs[k][p]["fps"] for k in resKeys for p in ["H-LANE v1", "H-LANE v2", "H-LANE v3"])
    ax2.set_ylim(0, maxFps * 1.18)
    ax2.set_title("(b) Multi-Resolution CPU Throughput Scaling")
    ax2.legend(loc = "upper left", fontsize = 6.8, frameon = True)
    for i, k in enumerate(resKeys):
        ax2.text(i, rs[k]["H-LANE v3"]["fps"] + maxFps * 0.03, f"{rs[k]['H-LANE v3']['fps']:.0f}", ha = "center", fontsize = 7.1, color = cGreen, fontweight = "bold")
    fig.tight_layout(w_pad = 1.5)
    for ext in ["pdf", "png"]:
        fig.savefig(figDir / f"lane_fig2_latency_scaling.{ext}", dpi = 300, bbox_inches = "tight")
    plt.close(fig)

    # Fig 3: Perturbation Stress Test
    modes = ["Clean", "Cast Shadows", "Dusk (Gamma=2.2)", "Sensor Noise (sigma=22)"]
    sr = summary["perturbation_stress_test"]["modes"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (7.16, 2.7))
    mShort = ["Clean", "Cast\nShadows", "Dusk\n(γ=2.2)", "Sensor\nNoise"]
    xm = np.arange(len(modes))
    bw = 0.25
    for offset, pname, col in [(-bw, "H-LANE v1", cRed), (0, "H-LANE v2", cBlue), (bw, "H-LANE v3", cGreen)]:
        ious = [sr[m][pname]["corridor_iou"] for m in modes]
        devs = [sr[m][pname]["mean_boundary_dev_px"] or 0.0 for m in modes]
        ax1.bar(xm + offset, ious, width = bw, color = col, edgecolor = "black", lw = 0.4, label = pname)
        ax2.bar(xm + offset, devs, width = bw, color = col, edgecolor = "black", lw = 0.4, label = pname)
    ax1.set_xticks(xm); ax1.set_xticklabels(mShort, fontsize = 7.4)
    ax1.set_ylabel("Lane-Corridor IoU vs. Clean Ref.")
    ax1.set_ylim(0, 1.22)
    ax1.set_title("(a) Geometric Overlap Under Perturbations")
    ax1.legend(loc = "upper center", ncol = 3, fontsize = 6.6, frameon = True)

    ax2.set_xticks(xm); ax2.set_xticklabels(mShort, fontsize = 7.4)
    ax2.set_ylabel("Mean Boundary Deviation (px)")
    ax2.set_ylim(0, 136)
    ax2.set_title("(b) Lateral Boundary Drift vs. Clean Ref.")
    ax2.legend(loc = "upper center", ncol = 3, fontsize = 6.6, frameon = True)
    fig.tight_layout(w_pad = 1.5)
    for ext in ["pdf", "png"]:
        fig.savefig(figDir / f"lane_fig3_perturbation_stress.{ext}", dpi = 300, bbox_inches = "tight")
    plt.close(fig)

    # Fig 4: Temporal Tracking Stability & Dashed/Solid Classification
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (7.16, 2.7))
    tSec = np.arange(len(traces["v1_xl"])) / summary["video"]["fps"]
    xc1 = 0.5 * (traces["v1_xl"] + traces["v1_xr"])
    xc2 = 0.5 * (traces["v2_xl"] + traces["v2_xr"])
    xc3 = 0.5 * (traces["v3_xl"] + traces["v3_xr"])
    ax1.plot(tSec, xc1, color = cRed, lw = 0.7, alpha = 0.65, label = f"H-LANE v1 (jitter {s720[0]['jitter_center_px']:.1f} px)")
    ax1.plot(tSec, xc2, color = cBlue, lw = 1.15, alpha = 0.9, label = f"H-LANE v2 (jitter {s720[1]['jitter_center_px']:.1f} px)")
    ax1.plot(tSec, xc3, color = cGreen, lw = 1.15, alpha = 0.9, label = f"H-LANE v3 (jitter {s720[2]['jitter_center_px']:.1f} px)")
    ax1.set_xlabel("Video Time (s)")
    ax1.set_ylabel("Ego Lane Centerline $x_c$ (px)")
    ax1.set_title("(a) Frame-to-Frame Centerline Stability")
    ax1.legend(loc = "lower right", fontsize = 6.7, frameon = True)

    kMa = np.ones(15) / 15.0
    loS = np.convolve(traces["v3_l_occ"], kMa, mode = "same")
    roS = np.convolve(traces["v3_r_occ"], kMa, mode = "same")
    ax2.plot(tSec, roS, color = cBlue, lw = 1.5, label = "Right Ego Boundary")
    ax2.plot(tSec, loS, color = cPurple, lw = 1.4, label = "Left Ego Boundary")
    ax2.axhline(0.78, color = "black", ls = "--", lw = 1.0, label = "Solid/Dashed Thresh. (0.78)")
    ax2.axvspan(14.0, 18.7, color = cGold, alpha = 0.22, label = "Exit Merge Zone")
    ax2.set_xlabel("Video Time (s)")
    ax2.set_ylabel("BEV Vertical Occupancy Ratio")
    ax2.set_ylim(0.25, 1.08)
    ax2.set_title("(b) Solid vs. Dashed Marking Classification (v3)")
    ax2.legend(loc = "lower left", fontsize = 6.5, frameon = True)
    fig.tight_layout(w_pad = 1.5)
    for ext in ["pdf", "png"]:
        fig.savefig(figDir / f"lane_fig4_temporal_curv_type.{ext}", dpi = 300, bbox_inches = "tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type = str, default = "test.mp4")
    parser.add_argument("--out", type = str, default = ".")
    parser.add_argument("--max_frames", type = int, default = 0, help = "0 = all frames")
    args, _ = parser.parse_known_args()

    tStart = time.perf_counter()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fpsVid = float(cap.get(cv2.CAP_PROP_FPS))

    print(f"Video: {args.video} ({w0}x{h0}, {fpsVid:.2f} FPS) | CPU: {platform.processor() or platform.machine()} ({os.cpu_count()} cores)")

    # Exp 1: Single-pass 720p sequential benchmark + collect every 10th frame for stress test
    g720 = buildGeometry(w0, h0)
    v2 = HLaneV2(g720, alpha = 0.25)
    v3 = HLaneV3(g720, alpha = 0.25)
    recs1, recs2, recs3, sampledFrames = [], [], [], []

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        recs1.append(runHLaneV1Frame(frame, g720))
        recs2.append(v2.step(frame))
        recs3.append(v3.step(frame))
        if idx % 10 == 0:
            sampledFrames.append((idx, frame.copy()))
        idx += 1
        if args.max_frames > 0 and idx >= args.max_frames:
            break
    cap.release()

    s720 = [
        summarizePipeline(recs1, "H-LANE v1", ["t_pre", "t_hough", "t_fit"]),
        summarizePipeline(recs2, "H-LANE v2", ["t_pre", "t_hough", "t_fit"]),
        summarizePipeline(recs3, "H-LANE v3", ["t_pre", "t_warp", "t_fit"]),
    ]
    v1Px = float(np.mean([r["edge_px"] for r in recs1]))
    v2Px = float(np.mean([r["mask_px"] for r in recs2]))

    print("\n[Experiment 1] 720p Full-Clip Benchmark:")
    for s in s720:
        print(f"  {s['pipeline']:10s} | Dual={s['dual_lane_rate_pct']:6.2f}% | Mean={s['mean_ms']:5.2f}ms (p95={s['p95_ms']:6.2f}ms, {s['fps']:5.1f} FPS) | Jitter={s['jitter_center_px']}px")

    # Exp 2: Multi-Resolution CPU Scaling (540p, 360p on first 300 frames)
    resScaling = {
        "720p": {s["pipeline"]: {"mean_ms": s["mean_ms"], "p95_ms": s["p95_ms"], "fps": s["fps"], "dual_pct": s["dual_lane_rate_pct"]} for s in s720}
    }
    nScale = min(300, idx)
    for label, (rw, rh) in [("540p", (960, 540)), ("360p", (640, 360))]:
        gr = buildGeometry(rw, rh)
        v2r, v3r = HLaneV2(gr), HLaneV3(gr)
        r1, r2, r3 = [], [], []
        cap = cv2.VideoCapture(args.video)
        for _ in range(nScale):
            ret, fr = cap.read()
            if not ret:
                break
            frs = cv2.resize(fr, (rw, rh), interpolation = cv2.INTER_AREA)
            r1.append(runHLaneV1Frame(frs, gr))
            r2.append(v2r.step(frs))
            r3.append(v3r.step(frs))
        cap.release()
        sr = [
            summarizePipeline(r1, "H-LANE v1", ["t_pre", "t_hough", "t_fit"]),
            summarizePipeline(r2, "H-LANE v2", ["t_pre", "t_hough", "t_fit"]),
            summarizePipeline(r3, "H-LANE v3", ["t_pre", "t_warp", "t_fit"]),
        ]
        resScaling[label] = {s["pipeline"]: {"mean_ms": s["mean_ms"], "p95_ms": s["p95_ms"], "fps": s["fps"], "dual_pct": s["dual_lane_rate_pct"]} for s in sr}
    print("\n[Experiment 2] Multi-Resolution Scaling done.")

    # Exp 3: Dashed vs Solid Lane Classification
    lo = np.array([r["l_occ"] for r in recs3])
    ro = np.array([r["r_occ"] for r in recs3])
    laneTypeStats = {}
    for segName, a, b in [("Straight_0_13s", 0, 390), ("Exit_Merge_14_19s", 420, 560), ("Solid_Shadow_20_30s", 600, len(lo))]:
        if a < len(lo):
            bEff = min(b, len(lo))
            laneTypeStats[segName] = {
                "frames": int(bEff - a),
                "left_mean_occ": round(float(lo[a:bEff].mean()), 3),
                "left_dashed_pct": round(float((lo[a:bEff] < 0.78).mean() * 100.0), 1),
                "right_mean_occ": round(float(ro[a:bEff].mean()), 3),
                "right_solid_pct": round(float((ro[a:bEff] >= 0.78).mean() * 100.0), 1),
                "right_dashed_pct": round(float((ro[a:bEff] < 0.78).mean() * 100.0), 1),
            }

    # Exp 4: Controlled Perturbation Stress Test
    print(f"\n[Experiment 4] Running Perturbation Stress Test on {len(sampledFrames)} sampled frames...")
    stressModes, keyOverlays = runStressTest(sampledFrames, g720)
    for m, d in stressModes.items():
        print(f"  {m:24s} | v1 IoU={d['H-LANE v1']['corridor_iou']:.3f} | v2 IoU={d['H-LANE v2']['corridor_iou']:.3f} | v3 IoU={d['H-LANE v3']['corridor_iou']:.3f}")

    summary = {
        "meta": {
            "cpu": platform.processor() or platform.machine(),
            "cpu_cores": os.cpu_count(),
            "opencv_version": cv2.__version__,
            "elapsed_seconds": round(time.perf_counter() - tStart, 2),
        },
        "video": {"w": w0, "h": h0, "fps": round(fpsVid, 3), "frames": idx, "duration_s": round(idx / fpsVid, 2)},
        "summary_720p": s720,
        "roi_active_px": {"v1_mean": round(v1Px, 1), "v2_v3_mean": round(v2Px, 1), "reduction_pct": round((1.0 - v2Px / max(v1Px, 1.0)) * 100.0, 2)},
        "resolution_scaling": resScaling,
        "lane_type_classification": laneTypeStats,
        "perturbation_stress_test": {"n_sampled_frames": len(sampledFrames), "modes": stressModes},
    }

    traces = {
        "v1_xl": np.array([r["xl_bot"] for r in recs1]), "v1_xr": np.array([r["xr_bot"] for r in recs1]),
        "v2_xl": np.array([r["xl_bot"] for r in recs2]), "v2_xr": np.array([r["xr_bot"] for r in recs2]),
        "v3_xl": np.array([r["xl_bot"] for r in recs3]), "v3_xr": np.array([r["xr_bot"] for r in recs3]),
        "v3_l_occ": lo, "v3_r_occ": ro,
    }

    saveFigures(args.out, summary, traces, keyOverlays, g720)

    outPath = Path(args.out)
    jsonPath = outPath / "lane_results_summary.json"
    with open(jsonPath, "w", encoding = "utf-8") as f:
        json.dump(summary, f, indent = 2)

    print(f"Saved results to {jsonPath} and figures to {outPath / 'lane_ieee_figures'}")


if __name__ == "__main__":
    main()
