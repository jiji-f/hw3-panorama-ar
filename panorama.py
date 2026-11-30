# -*- coding: utf-8 -*-
"""Панорама и плоская дополненная реальность."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Ожидается непустой массив конечных точек Nx2')
    center = points.mean(axis=0)
    centered = points - center
    distance = np.linalg.norm(centered, axis=1).mean()
    if not np.isfinite(distance) or distance == 0:
        raise ValueError('Невозможно нормализовать совпадающие точки')
    scale = np.sqrt(2) / distance
    T = np.array([[scale, 0, -scale * center[0]],
                  [0, scale, -scale * center[1]], [0, 0, 1]])
    return centered * scale, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    src, T_src = normalize_points(src)
    dst, T_dst = normalize_points(dst)
    if src.shape != dst.shape or len(src) < 4:
        raise ValueError('Для DLT нужны минимум четыре пары точек')
    x, y = src.T
    u, v = dst.T
    xyz = np.column_stack((x, y, np.ones(len(src))))
    A = np.zeros((2 * len(src), 9))
    A[::2, :3] = xyz
    A[1::2, 3:6] = xyz
    A[::2, 6:] = -u[:, None] * xyz
    A[1::2, 6:] = -v[:, None] * xyz
    # Для 8 строк нужна полная Vh, иначе SVD опустит вектор ядра.
    _, singular, vectors = np.linalg.svd(A, full_matrices=len(src) == 4)
    normalized = vectors[-1].reshape(3, 3)
    if singular[7] <= singular[0] * max(A.shape) * np.finfo(float).eps:
        raise ValueError('Вырожденная система DLT')
    if np.linalg.matrix_rank(normalized) < 3:
        raise ValueError('Вырожденная гомография')
    H = np.linalg.solve(T_dst, normalized @ T_src)
    if abs(H[2, 2]) <= np.finfo(float).eps * np.linalg.norm(H[2]):
        raise ValueError('Гомография не нормируется по H[2,2]')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if (src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape
            or len(src) < 4 or not np.isfinite(src).all() or not np.isfinite(dst).all()):
        raise ValueError('RANSAC требует минимум четыре конечные пары точек')
    if not np.isfinite(threshold) or threshold <= 0 or iterations < 1:
        raise ValueError('Некорректные параметры RANSAC')
    rng = np.random.default_rng(seed)
    best_score, best_mask = (0, -np.inf), None
    for _ in range(iterations):
        sample = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[sample], dst[sample])
        except ValueError:
            continue
        errors = np.linalg.norm(project(src, H) - dst, axis=1)
        mask = errors <= threshold
        score = (int(mask.sum()), -errors[mask].sum())
        if score[0] >= 4 and score > best_score:
            best_score, best_mask = score, mask
        if score[0] == len(src):
            break
    if best_mask is None:
        raise ValueError('RANSAC не нашёл гомографию')
    H = dlt(src[best_mask], dst[best_mask])
    mask = np.linalg.norm(project(src, H) - dst, axis=1) <= threshold
    if mask.sum() < 4:
        raise ValueError('После уточнения осталось меньше четырёх инлаеров')
    return H, mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    if detector == 'sift':
        extractor, norm = cv2.SIFT_create(), cv2.NORM_L2
    elif detector == 'orb':
        extractor, norm = cv2.ORB_create(nfeatures=2000), cv2.NORM_HAMMING
    else:
        raise ValueError('Неизвестный детектор: ' + str(detector))

    def describe(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return extractor.detectAndCompute(gray, None)

    keys1, desc1 = describe(image1)
    keys2, desc2 = describe(image2)
    if desc1 is None or desc2 is None or len(desc2) < 2:
        raise ValueError('Недостаточно дескрипторов')
    matches = []
    for neighbors in cv2.BFMatcher(norm).knnMatch(desc1, desc2, k=2):
        if len(neighbors) == 2:
            first, second = neighbors
            if first.distance < ratio * second.distance:
                matches.append(first)
    if len(matches) < 4:
        raise ValueError('Меньше четырёх соответствий после ratio test')
    return (np.float64([keys1[m.queryIdx].pt for m in matches]),
            np.float64([keys2[m.trainIdx].pt for m in matches]))


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → общая система координат; чёрный цвет не означает пустоту."""
    if not len(images) or len(images) != len(transforms):
        raise ValueError('Для каждого кадра нужна одна гомография')
    projected = []
    for image, H in zip(images, transforms):
        H = np.asarray(H, dtype=np.float64)
        corners = image_corners(image)
        denominator = corners @ H[2, :2] + H[2, 2]
        if denominator.min() <= 0 <= denominator.max():
            raise ValueError('Кадр пересекает линию бесконечности')
        projected.append(project(corners, H))
    bounds = np.concatenate(projected)
    if not np.isfinite(bounds).all():
        raise ValueError('Границы панорамы не конечны')
    left, top = np.floor(bounds.min(axis=0))
    width, height = map(int, np.ceil(bounds.max(axis=0)) - [left, top] + 1)
    shift = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
    total = np.zeros((height, width, *images[0].shape[2:]), np.float32)
    weights = np.zeros((height, width), np.float32)
    for image, H in zip(images, transforms):
        transform = shift @ H
        size = (width, height)
        warped = cv2.warpPerspective(image, transform, size, borderMode=cv2.BORDER_REPLICATE)
        source_mask = np.ones(image.shape[:2], np.uint8)
        mask = cv2.warpPerspective(source_mask, transform, size, flags=cv2.INTER_NEAREST)
        padded = np.pad(mask, 1)
        weight = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        total += warped * (weight[..., None] if warped.ndim == 3 else weight)
        weights += weight
    weights[weights == 0] = 1
    total /= weights[..., None] if total.ndim == 3 else weights
    return np.rint(total).clip(0, 255).astype(np.uint8), shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    if not 0 <= alpha <= 1:
        raise ValueError('alpha должна лежать в диапазоне [0, 1]')
    if previous is None or alpha == 1:
        return current
    target = (1 - alpha) * project(corners, previous) + alpha * project(corners, current)
    return dlt(corners, target)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    if not 0 <= opacity <= 1:
        raise ValueError('opacity должна лежать в диапазоне [0, 1]')
    size = (frame.shape[1], frame.shape[0])
    warped = cv2.warpPerspective(texture, H, size, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.ones(texture.shape[:2], np.uint8), H, size,
                               flags=cv2.INTER_NEAREST).astype(bool)
    result = frame.copy()
    result[mask] = cv2.addWeighted(frame, 1 - opacity, warped, opacity, 0)[mask]
    return result


def cylindrical_blend(images, transforms, anchor, focal):
    """Собрать кадры на цилиндре с осью через центр опорного кадра."""
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError('Фокусное расстояние должно быть положительным')
    center = image_corners(images[anchor]).mean(axis=0)
    boundaries = []
    for image, H in zip(images, transforms):
        corners = image_corners(image)
        rays = corners @ H[2, :2] + H[2, 2]
        if np.any(rays <= 0):
            raise ValueError('Кадр выходит за пределы передней полусферы')
        edges = np.linspace(corners, np.roll(corners, -1, axis=0), 128).reshape(-1, 2)
        x, y = (project(edges, H) - center).T
        boundaries.append(np.column_stack((focal * np.arctan(x / focal),
                                           y / np.hypot(1, x / focal))))
    bounds = np.concatenate(boundaries)
    left, top = np.floor(bounds.min(axis=0)).astype(int)
    right, bottom = np.ceil(bounds.max(axis=0)).astype(int)
    u, v = np.meshgrid(np.arange(left, right + 1), np.arange(top, bottom + 1))
    angle = u / focal
    planar = np.column_stack(((center[0] + focal * np.tan(angle)).ravel(),
                              (center[1] + v / np.cos(angle)).ravel()))
    total = np.zeros((*u.shape, *images[0].shape[2:]), np.float32)
    weights = np.zeros(u.shape, np.float32)
    for image, H in zip(images, transforms):
        samples = project(planar, np.linalg.inv(H))
        maps = samples.reshape(*u.shape, 2).astype(np.float32)
        warped = cv2.remap(image, maps, None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        source_mask = np.ones(image.shape[:2], np.uint8)
        mask = cv2.remap(source_mask, maps, None, cv2.INTER_NEAREST)
        distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        weight = (distance / max(u.shape)) ** 8
        total += warped * (weight[..., None] if warped.ndim == 3 else weight)
        weights += weight
    weights[weights == 0] = 1
    total /= weights[..., None] if total.ndim == 3 else weights
    return np.rint(total).clip(0, 255).astype(np.uint8)


def stitch(images, detector='sift', ratio=0.75, seed=0, *, anchor=0, focal=None):
    if not 0 <= anchor < len(images):
        raise ValueError('Опорный кадр должен входить в серию')
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    if anchor:
        to_anchor = np.linalg.inv(transforms[anchor])
        transforms = [to_anchor @ H for H in transforms]
    if focal is not None:
        return cylindrical_blend(images, transforms, anchor, focal), reports
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4,
             display=False, jitter_frames=0):
    if not 0 <= alpha <= 1 or jitter_frames < 0:
        raise ValueError('Некорректные параметры сглаживания или измерения дрожания')
    corners = image_corners(reference)
    tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
    last_corners, squared_motion, motion_samples = None, 0.0, 0
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                a, b = match_points(reference, frame, detector)
                H, inliers = ransac_homography(a, b, iterations=150)
                quad = project(corners, H).astype(np.float32)
                if (inliers.sum() < 6 or inliers.mean() < 0.25
                        or not np.isfinite(quad).all() or not cv2.isContourConvex(quad)
                        or cv2.contourArea(quad, oriented=True) < 16):
                    raise ValueError('Недостаточно подтверждений плоской цели')
                previous = smooth_homography(previous, H, corners, alpha)
                frame = overlay(frame, tex, previous)
                tracked += 1
                if count <= jitter_frames:
                    current_corners = project(corners, previous)
                    if last_corners is not None:
                        squared_motion += np.square(current_corners - last_corners).sum()
                        motion_samples += len(corners)
                    last_corners = current_corners
            except ValueError:
                previous = None  # При потере цели старую H не рисуем.
                last_corners = None
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    result = dict(frames=count, tracked=tracked, fps=count / elapsed)
    if jitter_frames:
        result.update(jitter_frames=min(jitter_frames, count),
                      jitter_corner_samples=motion_samples,
                      jitter_rms_px=float(np.sqrt(squared_motion / motion_samples))
                      if motion_samples else None)
    return result


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--focal', type=float, help='Фокусное расстояние цилиндрической проекции, px')
    p.add_argument('--anchor', type=int, default=0,
                   help='Индекс опорного кадра, начиная с нуля')
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    p.add_argument('--jitter-frames', type=int, default=0,
                   help='Число кадров неподвижного фрагмента с начала видео')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed,
                               anchor=args.anchor, focal=args.focal)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display,
                          jitter_frames=args.jitter_frames)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
