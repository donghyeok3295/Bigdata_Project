// 백엔드 연결 설정.
// apiBase가 null이면 브라우저 안의 목업(mock/mock-api.js)이 응답한다.
// 실제 FastAPI를 띄운 뒤에는 주소만 넣으면 화면 코드는 그대로 동작한다. 예: "http://localhost:8000"
window.APP_CONFIG = {
  apiBase: "http://localhost:8000",
};
