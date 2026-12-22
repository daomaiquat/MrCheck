export const PRESETS = {
  "vi-note": {
    lang: "vi",
    label: "Ghi chú (VI)",
    text: "Cuối tuần này mình tranh thủ viết một ghi chú ngắn để sữa lỗi lại bài chia sẻ trước khi đăng. Mình cũng cần xắp xếp lại lịch làm việc cho tuần tới. Vì trời mưa to nên đã khiến buổi hẹn bị hoãn lại.",
  },
  "vi-email": {
    lang: "vi",
    label: "Email (VI)",
    text: "Chào anh Minh, em gửi lại tài liệu đã chỉnh sữa theo góp ý hôm qua. Nhờ anh xắp xếp thời gian họp tuần tới giúp em nhé.",
  },
  "en-essay": {
    lang: "en",
    label: "Essay (EN)",
    text: "Yesterday I go to the cafe to prepare a informations for our community meetup, and everyone seemed excited about the workshop.",
  },
  "en-email": {
    lang: "en",
    label: "Work (EN)",
    text: "Hi Sarah, I am writing to share a informations about our schedule. Yesterday I go to the office early because have a meeting with the client.",
  },
};

export const SAMPLE_KEY = "vi-note";

const VI_CHARS = /[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]/i;

export function fallbackDetectLanguage(str) {
  return VI_CHARS.test(str) ? "vi" : "en";
}
