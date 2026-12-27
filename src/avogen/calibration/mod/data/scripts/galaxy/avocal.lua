package.path = package.path .. ";data/scripts/lib/?.lua"

-- namespace AvoCal
AvoCal = {}

local statNames = {
    "averageSize", "cargoHold", "centerOfMass", "durability", "energyYield", "gyroPower",
    "hangarSpace", "height", "hyperspacePower", "inertiaDampening", "length", "maintenance",
    "mass", "momentOfInertia", "pitch", "processingPower", "productionCapacity", "radarRadius",
    "roll", "shield", "storableEnergy", "thrust", "thrusterPower", "torpedoSpace", "volume",
    "width", "yaw"
}

local function encodeString(text)
    return '"' .. text:gsub('[%c"\\]', function(c) return string.format("\\u%04x", c:byte()) end) .. '"'
end

local function encodeNumber(number)
    -- JSON as written here has no infinity or NaN
    if number ~= number or number == math.huge or number == -math.huge then return "null" end
    return string.format("%.17g", number)
end

local function encode(value)
    if type(value) == "number" then return encodeNumber(value) end
    if type(value) == "string" then return encodeString(value) end
    if type(value) == "boolean" then return tostring(value) end
    if type(value) == "table" then
        if value[1] ~= nil then
            local items = {}
            for i, item in ipairs(value) do items[i] = encode(item) end
            return "[" .. table.concat(items, ",") .. "]"
        end
        local keys = {}
        for key in pairs(value) do keys[#keys + 1] = key end
        table.sort(keys)
        local fields = {}
        for i, key in ipairs(keys) do fields[i] = encodeString(key) .. ":" .. encode(value[key]) end
        return "{" .. table.concat(fields, ",") .. "}"
    end
    return "null"
end

-- "kind" comes first in every record, Python waits for {"kind":"done"
local function emit(kind, fields)
    local rest = fields and next(fields) and ("," .. encode(fields):sub(2)) or "}"
    print('AVOCAL|{"kind":' .. encodeString(kind) .. rest)
end

local function probeType(name)
    local value = BlockType[name]
    if value == nil and BlockType2 then value = BlockType2[name] end
    if value == nil then error("unknown block type") end
    emit("type", {name = name, value = tonumber(value)})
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
    emit("plan", {id = entry.id, stats = stats, money = plan:getMoneyValue(), resources = {plan:getResourceValue()}})
end

local function try(id, probe, argument)
    local ok, message = pcall(probe, argument)
    if not ok then emit("error", {id = id, message = tostring(message)}) end
end

local finished = false

function AvoCal.getUpdateInterval()
    return 0
end

function AvoCal.update()
    if finished then return end
    finished = true

    local ok, message = pcall(function()
        local input = include("avocal_input")
        for _, name in ipairs(input.types) do try(name, probeType, name) end
        for _, entry in ipairs(input.plans) do try(entry.id, probePlan, entry) end
    end)
    if not ok then emit("error", {id = "input", message = tostring(message)}) end

    emit("done")
    Server():stop()
end
