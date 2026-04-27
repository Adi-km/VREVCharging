-- Lerp Camera To Kiosk
-- 3-point camera path: car → intermediate (exit car) → kiosk.
-- The intermediate point is behind the kiosk (opposite facing direction)
-- at a configurable distance, at kiosk height — simulating exiting the car.

local C = {}

C.name = 'Lerp Camera To Kiosk'
C.description = "3-point camera move: car → exit-car point → kiosk view."
C.category = 'once_p_duration'
C.color = ui_flowgraph_editor.nodeColors.camera
C.icon = ui_flowgraph_editor.nodeIcons.camera
C.tags = {'camera','lerp','kiosk','charging','interpolate','smooth'}

C.pinSchema = {
  { dir = 'in', type = 'vec3',   name = 'targetPos',    description = 'Kiosk camera position (vec3).' },
  { dir = 'in', type = 'quat',   name = 'targetRot',    description = 'Kiosk camera rotation (quat).' },
  { dir = 'in', type = 'number', name = 'duration',     description = 'Total duration in seconds.', hardcoded = true, default = 4 },
  { dir = 'in', type = 'number', name = 'exitDistance', description = 'Distance behind kiosk for the exit-car point.', hardcoded = true, default = 5 },
  { dir = 'in', type = 'number', name = 'fov',          description = 'Field of view.', hardcoded = true, default = 60, hidden = true },
  { dir = 'out', type = 'string', name = 'pathName',    description = 'Name of the generated camera path.' },
  { dir = 'out', type = 'vec3',   name = 'carPos',      description = 'Captured car camera position (for reverse node).' },
  { dir = 'out', type = 'quat',   name = 'carRot',      description = 'Captured car camera rotation (for reverse node).' },
}

function C:workOnce()
  local duration = self.pinIn.duration.value or 4
  local fov = self.pinIn.fov.value or 60
  local exitDist = self.pinIn.exitDistance.value or 5

  -- Capture current camera (in-car) as start point
  local startPos = core_camera.getPosition()
  local startRot = core_camera.getQuat()

  local targetPos = vec3(self.pinIn.targetPos.value)
  local targetRot = quat(self.pinIn.targetRot.value)

  -- Output car pos/rot so the reverse node can use them
  self.pinOut.carPos.value = { startPos.x, startPos.y, startPos.z }
  self.pinOut.carRot.value = { startRot.x, startRot.y, startRot.z, startRot.w }

  -- Compute the kiosk forward direction and its opposite
  local kioskFwd = targetRot * vec3(0, 1, 0)
  local oppositeDir = vec3(-kioskFwd.x, -kioskFwd.y, 0):normalized()

  -- Intermediate point: behind the kiosk at exitDistance, at kiosk height
  local midPos = targetPos + oppositeDir * exitDist
  midPos.z = targetPos.z
  -- At the midpoint, camera looks toward the kiosk
  local midRot = quatFromDir(targetPos - midPos, vec3(0, 0, 1))

  -- Marker template
  local m = { fov = fov, movingEnd = true, movingStart = true, pos = {}, rot = {}, time = 0, trackPosition = false }

  -- Marker 1: car (start)
  local from = deepcopy(m)
  from.pos = startPos
  from.rot = startRot
  from.time = 0
  from.movingStart = false

  -- Marker 2: intermediate (exit car, standing behind kiosk)
  local mid = deepcopy(m)
  mid.pos = midPos
  mid.rot = midRot
  mid.time = duration * 0.45

  -- Marker 3: kiosk view
  local to = deepcopy(m)
  to.pos = targetPos
  to.rot = targetRot
  to.time = duration
  to.movingEnd = false

  local path = { looped = false, manualFov = false, markers = { from, mid, to } }

  local name = self.mgr.modules.camera:getUniqueName(self.id .. "kioskLerp")
  self.mgr.modules.camera:addCustomPath(name, path, true)
  self.pinOut.pathName.value = name
end

return _flowgraph_createNode(C)
