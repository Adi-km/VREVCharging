-- Lerp Camera From Kiosk
-- 3-point camera path: kiosk → intermediate (exit-car point) → car.
-- The intermediate point is behind the kiosk (opposite facing direction)
-- at a configurable distance — the reverse of lerpCamToKiosk.

local C = {}

C.name = 'Lerp Camera From Kiosk'
C.description = "3-point camera move: kiosk view → exit-car point → car view."
C.category = 'once_p_duration'
C.color = ui_flowgraph_editor.nodeColors.camera
C.icon = ui_flowgraph_editor.nodeIcons.camera
C.tags = {'camera','lerp','kiosk','charging','interpolate','smooth','reverse'}

C.pinSchema = {
  { dir = 'in', type = 'vec3',   name = 'kioskPos',     description = 'Kiosk camera position (vec3).' },
  { dir = 'in', type = 'quat',   name = 'kioskRot',     description = 'Kiosk camera rotation (quat).' },
  { dir = 'in', type = 'vec3',   name = 'carPos',       description = 'Car camera position to return to (from forward node output).' },
  { dir = 'in', type = 'quat',   name = 'carRot',       description = 'Car camera rotation to return to (from forward node output).' },
  { dir = 'in', type = 'number', name = 'duration',     description = 'Total duration in seconds.', hardcoded = true, default = 4 },
  { dir = 'in', type = 'number', name = 'exitDistance', description = 'Distance behind kiosk for the exit-car point.', hardcoded = true, default = 5 },
  { dir = 'in', type = 'number', name = 'fov',          description = 'Field of view.', hardcoded = true, default = 60, hidden = true },
  { dir = 'out', type = 'string', name = 'pathName',    description = 'Name of the generated camera path.' },
}

function C:workOnce()
  local duration = self.pinIn.duration.value or 4
  local fov = self.pinIn.fov.value or 60
  local exitDist = self.pinIn.exitDistance.value or 5

  local kioskPos = vec3(self.pinIn.kioskPos.value)
  local kioskRot = quat(self.pinIn.kioskRot.value)
  local carPos = vec3(self.pinIn.carPos.value)
  local carRot = quat(self.pinIn.carRot.value)

  -- Compute the same intermediate point as the forward node
  local kioskFwd = kioskRot * vec3(0, 1, 0)
  local oppositeDir = vec3(-kioskFwd.x, -kioskFwd.y, 0):normalized()

  local midPos = kioskPos + oppositeDir * exitDist
  midPos.z = kioskPos.z
  local midRot = quatFromDir(kioskPos - midPos, vec3(0, 0, 1))

  -- Marker template
  local m = { fov = fov, movingEnd = true, movingStart = true, pos = {}, rot = {}, time = 0, trackPosition = false }

  -- Marker 1: kiosk (start, reverse direction)
  local from = deepcopy(m)
  from.pos = kioskPos
  from.rot = kioskRot
  from.time = 0
  from.movingStart = false

  -- Marker 2: intermediate (exit-car point, looking back at kiosk)
  local mid = deepcopy(m)
  mid.pos = midPos
  mid.rot = midRot
  mid.time = duration * 0.55

  -- Marker 3: car (end, back in the vehicle)
  local to = deepcopy(m)
  to.pos = carPos
  to.rot = carRot
  to.time = duration
  to.movingEnd = false

  local path = { looped = false, manualFov = false, markers = { from, mid, to } }

  local name = self.mgr.modules.camera:getUniqueName(self.id .. "kioskReturn")
  self.mgr.modules.camera:addCustomPath(name, path, true)
  self.pinOut.pathName.value = name
end

return _flowgraph_createNode(C)
