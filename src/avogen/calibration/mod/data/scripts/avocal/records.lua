-- Prints records as JSON lines, used by the galaxy script and the sector script.
AvoCalRecords = {}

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
function AvoCalRecords.emit(kind, fields)
    local rest = fields and next(fields) and ("," .. encode(fields):sub(2)) or "}"
    print('AVOCAL|{"kind":' .. encodeString(kind) .. rest)
end

function AvoCalRecords.try(id, probe, argument)
    local ok, message = pcall(probe, argument)
    if not ok then AvoCalRecords.emit("error", {id = id, message = tostring(message)}) end
end

return AvoCalRecords
