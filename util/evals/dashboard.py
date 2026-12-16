"""Local annotation server with validated atomic saves."""
import math
from flask import Flask, jsonify, request, send_from_directory
from .common import EVAL, OUTPUTS, read_json, write_json, sha256

def validate_annotation(payload, frame):
    if not isinstance(payload, dict) or set(payload.get('blades', {})) != {'left', 'right'}:
        raise ValueError('Annotate or mark both blades unobservable before continuing.')
    for side, blade in payload['blades'].items():
        if blade.get('status') not in ('annotated', 'unobservable'):
            raise ValueError(f'{side}: choose annotated or unobservable.')
        if blade['status'] == 'unobservable':
            if not str(blade.get('reason', '')).strip():
                raise ValueError(f'{side}: provide an exclusion reason.')
            continue
        points = blade.get('points', [])
        if len(points) < 4:
            raise ValueError(f'{side}: click at least four points in guard-to-tip order.')
        if type(blade.get('tip_visible')) is not bool:
            raise ValueError('Tip visibility must be specified.')
        for point in points:
            if not isinstance(point, list) or len(point) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point):
                raise ValueError('Points must be finite x/y coordinates.')
            if not (0 <= point[0] <= frame['width']-1 and 0 <= point[1] <= frame['height']-1):
                raise ValueError('Point lies outside the image.')
        if len(set(map(tuple, points))) != len(points):
            raise ValueError('Remove duplicate points.')
    return dict(schema_version=1, frame_id=frame['id'], coordinate_system='original source pixels',
                manifest_sha256=sha256(OUTPUTS/'manifest.json'), blades=payload['blades'])

def create_app():
    app = Flask(__name__)
    def current_frames():
        return {f['id']:f for f in read_json(OUTPUTS/'manifest.json')['frames']}
    @app.get('/')
    def index():
        return send_from_directory(EVAL, 'dashboard.html')
    @app.get('/api/frames')
    def listing():
        return jsonify([dict(f, manifest_sha256=sha256(OUTPUTS/'manifest.json'), saved=(OUTPUTS/'annotations'/f'{f["id"]}.json').exists()) for f in current_frames().values()])
    @app.get('/frames/<path:name>')
    def image(name):
        return send_from_directory(EVAL/'frames', name)
    @app.route('/api/annotations/<frame_id>', methods=['GET', 'POST'])
    def annotation(frame_id):
        frames = current_frames()
        if frame_id not in frames:
            return jsonify(error='Unknown frame'), 404
        path = OUTPUTS/'annotations'/f'{frame_id}.json'
        if request.method == 'GET':
            return jsonify(read_json(path) if path.exists() else None)
        payload = request.get_json()
        if not isinstance(payload, dict) or payload.get('manifest_sha256') != sha256(OUTPUTS/'manifest.json'):
            return jsonify(error='Dataset changed. Reload the dashboard before saving.'), 409
        try:
            value = validate_annotation(payload, frames[frame_id])
        except (ValueError, TypeError, AttributeError) as error:
            return jsonify(error=str(error)), 400
        write_json(path, value)
        return jsonify(saved=True)
    return app
