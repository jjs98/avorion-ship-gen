package.path = package.path .. ";data/scripts/lib/?.lua;data/scripts/?.lua"

-- namespace AvoCal
AvoCal = {}

local records = include("avocal/records")

local statNames = {
    "averageSize", "cargoHold", "centerOfMass", "durability", "energyYield", "gyroPower",
    "hangarSpace", "height", "hyperspacePower", "inertiaDampening", "length", "maintenance",
    "mass", "momentOfInertia", "pitch", "processingPower", "productionCapacity", "radarRadius",
    "roll", "shield", "storableEnergy", "thrust", "thrusterPower", "torpedoSpace", "volume",
    "width", "yaw"
}

-- sector used for the ships, away from the start area
local sectorX, sectorY = 0, 500
-- the sector script creates and measures the ships, reports "done" and stops the server
local sectorCode = [[
    function run() Sector():addScriptOnce("data/scripts/sector/avocal.lua") end
]]

local function probeType(name)
    local value = BlockType[name]
    if value == nil and BlockType2 then value = BlockType2[name] end
    if value == nil then error("unknown block type") end
    records.emit("type", {name = name, value = tonumber(value)})
end

local function probePlan(entry)
    local plan = LoadPlanFromString(entry.xml)
    local statistics = plan:getStats()
    local stats = {}
    for _, name in ipairs(statNames) do
        local value = statistics[name]
        if type(value) == "number" then
            stats[name] = value
        else
            stats[name] = {value.x, value.y, value.z}
        end
    end
    local fields = {id = entry.id, stats = stats, money = plan:getMoneyValue(), resources = {plan:getResourceValue()}}
    if entry.details then
        fields.drain = statistics:getTotalEnergyDrain()
        -- forceMaterial turns a block that does not exist in a material into another type
        fields.allowed = {}
        for material = 0, 6 do
            local forced = LoadPlanFromString(entry.xml)
            forced:forceMaterial(Material(material))
            fields.allowed[material + 1] = forced:getBlockType(forced.rootIndex)
        end
    end
    records.emit("plan", fields)
end

local function finish()
    records.emit("done")
    Server():stop()
end

local state = "start"

function AvoCal.getUpdateInterval()
    return 0
end

local function step()
    if state == "start" then
        state = "finished"
        local input = include("avocal_input")
        for _, name in ipairs(input.types) do records.try(name, probeType, name) end
        for _, entry in ipairs(input.plans) do records.try(entry.id, probePlan, entry) end
        if #(input.ships or {}) + #(input.scans or {}) == 0 then return finish() end
        Galaxy():loadSector(sectorX, sectorY)
        state = "loading"
    elseif state == "loading" and Galaxy():sectorLoaded(sectorX, sectorY) then
        runSectorCode(sectorX, sectorY, true, sectorCode, "run")
        state = "finished"
    end
end

function AvoCal.update()
    local ok, message = pcall(step)
    if not ok then
        state = "finished"
        records.emit("error", {id = "input", message = tostring(message)})
        finish()
    end
end
